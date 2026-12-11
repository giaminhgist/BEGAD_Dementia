"""Shapes, family-block isolation, epsilon-safe normalisation, prototypes, tau/alpha."""
from __future__ import annotations

import math

import pandas as pd
import pytest
import torch

from GazeProto import models


@pytest.fixture
def net(real_pcfg):
    torch.manual_seed(0)
    return models.GazeProtoNet(
        real_pcfg["encoder"], real_pcfg["temperature_init"],
        tuple(real_pcfg["temperature_bounds"]), real_pcfg["alpha_init"]).eval()


def test_shapes_through_every_stage(net):
    x = torch.randn(7, 125)
    enc = net.encoder
    assert enc.family_outputs(x).shape == (7, 80)
    assert enc.common(x[:, 120:]).shape == (7, 4)
    assert enc.concat_features(x).shape == (7, 84)
    v = enc(x)
    assert v.shape == (7, 32)
    z = net.embed(x)
    assert z.shape == (7, 32)
    protos = net.prototypes(z, torch.tensor([0, 1, 0, 1, 0, 1, 1]))
    assert protos.shape == (2, 32)
    assert net.direct(x).shape == (7, 2)
    assert net.combined_logits(z, x, protos).shape == (7, 2)
    assert enc.w1.shape == (20, 6, 4) and enc.b1.shape == (20, 4)
    assert type(enc.common) is torch.nn.Linear
    assert enc.common.in_features == 5 and enc.common.out_features == 4
    assert type(net.direct) is torch.nn.Linear
    assert net.direct.in_features == 125 and net.direct.out_features == 2
    # trunk: Linear(84,64)-ReLU-Dropout(0.2)-Linear(64,32)-ReLU
    assert [type(m).__name__ for m in enc.trunk] == ["Linear", "ReLU", "Dropout", "Linear", "ReLU"]
    assert enc.trunk[0].in_features == 84 and enc.trunk[2].p == 0.2


@pytest.mark.parametrize("f,j", [(0, 0), (3, 5), (19, 2), (7, 1)])
def test_family_block_isolation(net, f, j):
    x = torch.randn(5, 125)
    x2 = x.clone()
    x2[:, 6 * f + j] += 3.0
    a, b = net.encoder.family_outputs(x), net.encoder.family_outputs(x2)
    changed = (a - b).abs().reshape(5, 20, 4).amax(dim=(0, 2)) > 0
    assert changed.nonzero().flatten().tolist() == [f]
    # commons untouched by family columns, family blocks untouched by common columns
    assert torch.equal(net.encoder.common(x[:, 120:]), net.encoder.common(x2[:, 120:]))
    x3 = x.clone()
    x3[:, 122] += 3.0
    assert torch.equal(net.encoder.family_outputs(x), net.encoder.family_outputs(x3))
    assert not torch.equal(net.encoder.common(x[:, 120:]), net.encoder.common(x3[:, 120:]))


def test_family_blocks_have_independent_parameters(net):
    x = torch.zeros(1, 125)
    out = net.encoder.family_outputs(x).reshape(20, 4)
    assert not torch.allclose(out[0], out[1])  # same input, different weights


def test_embed_with_norm_regular_and_zero_case():
    v = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1e-9, 0.0], [0.0, 2.0]])
    z, n = models.embed_with_norm(v)
    assert n == 2
    assert torch.allclose(z[0], torch.tensor([0.6, 0.8]))
    assert torch.equal(z[1], torch.zeros(2)) and torch.equal(z[2], torch.zeros(2))
    assert torch.allclose(z[3], torch.tensor([0.0, 1.0]))


def test_embed_with_norm_gradient_is_finite_at_zero():
    v = torch.zeros(2, 3, requires_grad=True)
    z, _ = models.embed_with_norm(v)
    z.sum().backward()
    assert torch.isfinite(v.grad).all()


def test_collapse_counter_on_model(net):
    net.counters.reset()
    net.embed(torch.randn(4, 125))
    assert net.counters.n_embeddings == 4 and net.counters.n_collapsed == 0
    # force collapse: zero the last trunk layer
    with torch.no_grad():
        net.encoder.trunk[3].weight.zero_()
        net.encoder.trunk[3].bias.zero_()
    z = net.embed(torch.randn(3, 125))
    assert torch.equal(z, torch.zeros_like(z))
    assert net.counters.n_collapsed == 3 and net.counters.n_embeddings == 7
    assert net.counters.collapse_fraction == pytest.approx(3 / 7)


def test_prototypes_are_unit_class_means_and_count_zero():
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
    y = torch.tensor([0, 0, 1, 1])
    p, n_zero = models.class_prototypes(z, y)
    assert n_zero == 1  # class 1 mean is exactly zero
    assert torch.allclose(p[0], torch.tensor([1.0, 1.0]) / math.sqrt(2))
    assert torch.equal(p[1], torch.zeros(2))
    p2, n2 = models.class_prototypes(z[:2], torch.tensor([0, 0]))  # empty class 1
    assert n2 == 1 and torch.equal(p2[1], torch.zeros(2))


def test_zero_prototype_counter_on_model(net):
    net.counters.reset()
    z = torch.randn(4, 32)
    net.prototypes(z, torch.zeros(4, dtype=torch.long))
    assert net.counters.n_zero_prototypes == 1 and net.counters.n_prototypes == 2


def test_tau_range_and_init(net, real_pcfg):
    lo, hi = real_pcfg["temperature_bounds"]
    assert (lo, hi, real_pcfg["temperature_init"]) == (0.25, 1.0, 0.3)
    assert net.tau.item() == pytest.approx(real_pcfg["temperature_init"], abs=1e-6)
    assert net.raw_tau.item() == pytest.approx(math.log((0.05 / 0.75) / (1 - 0.05 / 0.75)),
                                               abs=1e-5)
    for raw in (-1000.0, -5.0, 0.0, 5.0, 1000.0):
        with torch.no_grad():
            net.raw_tau.fill_(raw)
        assert lo - 1e-6 <= net.tau.item() <= hi + 1e-6   # float32 rounding at the bounds
    with torch.no_grad():
        net.raw_tau.fill_(-1000.0)
    assert net.tau.item() == pytest.approx(lo)
    with torch.no_grad():
        net.raw_tau.fill_(1000.0)
    assert net.tau.item() == pytest.approx(hi)


def test_alpha_init_and_positivity(net):
    assert net.alpha.item() == pytest.approx(0.5, abs=1e-6)
    for raw in (-50.0, 0.0, 50.0):
        with torch.no_grad():
            net.raw_alpha.fill_(raw)
        assert net.alpha.item() > 0


def test_combined_logits_formula(net):
    x = torch.randn(4, 125)
    z = net.embed(x)
    p = net.prototypes(z, torch.tensor([0, 1, 0, 1]))
    expected = z @ p.T / net.tau + net.alpha * net.direct(x)
    assert torch.allclose(net.combined_logits(z, x, p), expected)


def test_no_linear_skip_drops_direct_path(real_pcfg):
    enc = dict(real_pcfg["encoder"], linear_skip=False)
    net = models.GazeProtoNet(enc).eval()
    x = torch.randn(3, 125)
    z = net.embed(x)
    p = net.prototypes(z, torch.tensor([0, 1, 0]))
    assert torch.allclose(net.combined_logits(z, x, p), z @ p.T / net.tau)


def test_feature_dictionary_order_is_family_major(repo_root):
    names = pd.read_csv(repo_root / "dataset/dementia_features/feature_dictionary.csv")["name"]
    names = names.tolist()
    assert len(names) == 125
    tasks = [n.split("__")[1] for n in names[:6]]
    assert len(set(tasks)) == 6
    for f in range(20):
        block = names[6 * f:6 * f + 6]
        assert len({n.split("__")[0] for n in block}) == 1, f
        assert [n.split("__")[1] for n in block] == tasks, f
    assert len({names[6 * f].split("__")[0] for f in range(20)}) == 20
    assert all("__" not in n for n in names[120:])


def test_parameter_count(net):
    n2 = sum(p.numel() for p in net.parameters())
    # family 20*(6*4+4)=560, commons 5*4+4=24, trunk 84*64+64+64*32+32=7520,
    # direct 125*2+2=252, raw_tau + raw_alpha = 2
    assert n2 == 560 + 24 + 7520 + 252 + 2


@pytest.mark.parametrize("f,j", [(0, 0), (3, 5), (19, 2)])
def test_block_isolation(net, f, j):
    net.eval()
    x = torch.randn(5, 125)
    x2 = x.clone()
    x2[:, 6 * f + j] += 3.0
    a, b = net.encoder.family_outputs(x), net.encoder.family_outputs(x2)
    changed = (a - b).abs().reshape(5, 20, 4).amax(dim=(0, 2)) > 0
    assert changed.nonzero().flatten().tolist() == [f]
    assert torch.equal(net.encoder.common(x[:, 120:]), net.encoder.common(x2[:, 120:]))


def test_blocks_are_linear_and_ignore_train_mode(net):
    """No ReLU / dropout: blocks are exactly affine and identical in train and eval mode."""
    x = torch.randn(6, 125)
    net.eval()
    fam_eval, com_eval, dir_eval = (net.encoder.family_outputs(x),
                                    net.encoder.common(x[:, 120:]), net.direct(x))
    net.train()
    assert torch.equal(net.encoder.family_outputs(x), fam_eval)
    assert torch.equal(net.encoder.common(x[:, 120:]), com_eval)
    assert torch.equal(net.direct(x), dir_eval)
    # affine: f(a) + f(b) - f(0) == f(a + b)
    a, b, zero = torch.randn(3, 125), torch.randn(3, 125), torch.zeros(3, 125)
    fo = net.encoder.family_outputs
    torch.testing.assert_close(fo(a) + fo(b) - fo(zero), fo(a + b), atol=1e-5, rtol=1e-5)


def test_family_blocks_equal_20_linear_layers(net):
    enc = net.encoder
    x = torch.randn(9, 125)
    outs = []
    for f in range(20):
        lin = torch.nn.Linear(6, 4)
        with torch.no_grad():
            lin.weight.copy_(enc.w1[f].T), lin.bias.copy_(enc.b1[f])
        outs.append(lin(x[:, 6 * f:6 * f + 6]))
    torch.testing.assert_close(enc.family_outputs(x), torch.cat(outs, dim=1).detach(),
                               atol=1e-5, rtol=1e-5)


def test_state_dict_keys_and_shapes(net):
    shapes = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    assert shapes == {
        "raw_tau": (), "raw_alpha": (),
        "encoder.w1": (20, 6, 4), "encoder.b1": (20, 4),
        "encoder.common.weight": (4, 5), "encoder.common.bias": (4,),
        "encoder.trunk.0.weight": (64, 84), "encoder.trunk.0.bias": (64,),
        "encoder.trunk.3.weight": (32, 64), "encoder.trunk.3.bias": (32,),
        "direct.weight": (2, 125), "direct.bias": (2,)}
