"""Early stopping, config mapping, leakage guards and the outer-fold protocol."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from GazeProto import episodes as ep
from GazeProto import train

from GazeProto import models as gp_models


# ------------------------------------------------------------------ warmup (D13)
def test_lr_at_step_linear_warmup_then_constant():
    lr, w = 3e-4, 100
    assert train.lr_at_step(0, lr, w) == pytest.approx(lr / 100)
    assert train.lr_at_step(49, lr, w) == pytest.approx(lr * 0.5)
    assert train.lr_at_step(99, lr, w) == pytest.approx(lr)
    assert train.lr_at_step(100, lr, w) == lr and train.lr_at_step(5000, lr, w) == lr
    steps = [train.lr_at_step(i, lr, w) for i in range(100)]
    assert all(b > a for a, b in zip(steps, steps[1:]))
    assert train.lr_at_step(0, lr, 0) == lr                      # warmup disabled


def test_real_config_is_the_single_fixed_config(real_pcfg):
    s = train.settings_from_config(real_pcfg)
    assert (s.lr, s.weight_decay) == (1e-4, 1e-3)
    assert (s.warmup_epochs, s.label_smoothing) == (5, 0.1)
    assert (s.max_epochs, s.patience, s.min_epochs, s.smoothing_window) == (200, 15, 20, 3)
    assert (s.episodes_per_epoch, s.grad_clip) == (20, 5.0)
    assert s.warmup_steps == 100
    assert s.schedule == tuple(ep.build_schedule(12, 16, 4, 8))
    assert "configs" not in real_pcfg


def test_runner_applies_warmup_to_optimizer_steps(small_pcfg, synthetic):
    x_all, y_all, subj, folds = arrays(synthetic)
    tr, va = folds.outer[0]
    pcfg = copy.deepcopy(small_pcfg)
    pcfg["training"]["warmup_epochs"] = 3                        # 3 epochs x 2 episodes = 6 steps
    settings = train.settings_from_config(pcfg)
    runner = train.FitRunner(x_all[tr], y_all[tr], subj[tr], settings, pcfg, 0, 0, 0,
                             x_all[va], y_all[va])
    rows = [runner.train_epoch() for _ in range(5)]
    lr = settings.lr
    expected = [lr * (i + 1) / 6 for i in range(6)] + [lr] * 4
    assert runner.step_lrs == pytest.approx(expected)
    assert [r["lr"] for r in rows] == pytest.approx([expected[1], expected[3], expected[5],
                                                     lr, lr])


# --------------------------------------------------- lockstep epoch selection (D14)
def make_selector(patience=15, min_epochs=20):
    return train.LockstepSelector(patience, min_epochs, window=3)


def feed(sel, aucs, ces=None):
    ces = [0.5] * len(aucs) if ces is None else ces
    for a, c in zip(aucs, ces):
        sel.update(np.full(4, a), np.full(4, c))
    return sel


def test_selector_mean_and_trailing_smoothing():
    sel = make_selector()
    sel.update(np.array([0.6, 0.8, 0.7, 0.9]), np.full(4, 0.5))
    sel.update(np.array([0.8, 0.8, 0.8, 0.8]), np.full(4, 0.5))
    sel.update(np.array([0.9, 0.9, 0.9, 0.9]), np.full(4, 0.5))
    sel.update(np.array([0.5, 0.5, 0.5, 0.5]), np.full(4, 0.5))
    assert sel.mean_auc == pytest.approx([0.75, 0.8, 0.9, 0.5])
    assert sel.smoothed == pytest.approx([0.75, 0.775, (0.75 + 0.8 + 0.9) / 3,
                                          (0.8 + 0.9 + 0.5) / 3])
    assert sel.e_star() == 3


def test_selector_stop_rule_needs_min_epochs_and_patience():
    sel = make_selector(15, 20)
    stops = []
    for epoch in range(1, 60):
        sel.update(np.full(4, 0.7), np.full(4, 0.5))           # constant: never strictly improves
        if sel.should_stop(epoch):
            stops.append(epoch)
            break
    assert stops == [20]                                        # bad = 19 >= 15 but epoch < 20 before
    # improvement until epoch 10, then flat: bad reaches 15 at epoch 25
    sel = make_selector()
    aucs = [0.5 + 0.01 * e for e in range(1, 11)]
    stop = None
    for epoch in range(1, 60):
        a = aucs[epoch - 1] if epoch <= 10 else 0.4
        sel.update(np.full(4, a), np.full(4, 0.5))
        if sel.should_stop(epoch):
            stop = epoch
            break
    # smoothed (trailing 3) peaks at epoch 10 and only falls afterwards
    assert stop == 25 and sel.e_star() == 10


def test_selector_patience_blocks_until_15_non_improving_epochs():
    sel = make_selector(15, 20)
    feed(sel, [0.5 + 0.01 * e for e in range(1, 26)])          # improves every epoch to 25
    for epoch in range(26, 40):
        sel.update(np.full(4, 0.1), np.full(4, 0.5))
        assert not sel.should_stop(epoch)                      # 14 or fewer bad epochs by 39
    sel.update(np.full(4, 0.1), np.full(4, 0.5))               # epoch 40: smoothed bad count 15
    assert sel.should_stop(40) and sel.e_star() == 25


def test_selector_ties_prefer_smaller_ce_then_earlier_epoch():
    sel = make_selector()
    # smoothed curve with a three-way tie (epochs 1, 2, 3 all 0.8) is built from constant AUCs
    feed(sel, [0.8, 0.8, 0.8], ces=[0.5, 0.4, 0.4])
    assert sel.e_star() == 2                                    # smaller CE wins, then earlier
    sel = make_selector()
    feed(sel, [0.8, 0.8, 0.8], ces=[0.5, 0.5, 0.5])
    assert sel.e_star() == 1                                    # full tie -> earliest epoch
    sel = make_selector()
    feed(sel, [0.8, 0.8, 0.8], ces=[0.5, 0.6, 0.3])
    assert sel.e_star() == 3
    sel = make_selector()
    feed(sel, [0.7, 0.9, 0.9, 0.5, 0.5, 0.5], ces=[0.1, 0.9, 0.2, 0.0, 0.0, 0.0])
    # smoothed: .7 .8 .8333 .7667 .6333 .5 -> unique max at epoch 3
    assert sel.e_star() == 3


def test_selector_improvement_must_be_strict():
    sel = make_selector(patience=3, min_epochs=1)
    feed(sel, [0.8, 0.8, 0.8, 0.8])
    assert sel.bad == 3 and sel.should_stop(4)


def test_selector_nan_fold_auc_is_ignored_in_mean():
    sel = make_selector()
    sel.update(np.array([0.8, np.nan, 0.6, 0.7]), np.full(4, 0.5))
    assert sel.mean_auc[0] == pytest.approx(0.7)


def test_fit_seeds_distinct_and_stable():
    assert train.fit_seeds(3, 1, 2)[0] == train.fit_seeds(3, 1, 2)[0]
    assert len({train.fit_seeds(3, 1, j)[0] for j in (-1, 0, 1, 2, 3)}) == 5
    assert train.fit_seeds(3, 1, 0)[0] != train.fit_seeds(4, 1, 0)[0]


def test_dropout_is_0_2_only_in_trunk(real_pcfg):
    assert real_pcfg["encoder"]["dropout"] == 0.2
    model = train.make_model(real_pcfg, 0)
    drops = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    assert len(drops) == 1 and drops[0].p == 0.2
    assert model.encoder.trunk[2] is drops[0]


# -------------------------------------------------------------------------- helpers
def arrays(synthetic):
    frame = synthetic["frame"]
    return (frame[synthetic["feature_names"]].to_numpy(), synthetic["labels"],
            frame["subject_id"].to_numpy(), synthetic["folds"])


def nodrop(pcfg):
    pcfg = copy.deepcopy(pcfg)
    pcfg["encoder"]["dropout"] = 0.0
    return pcfg


# ------------------------------------------------------------ prototype leakage guards
def test_training_prototypes_come_only_from_support(small_pcfg, synthetic):
    x_all, y_all, subj, _ = arrays(synthetic)
    pcfg = nodrop(small_pcfg)
    model = train.make_model(pcfg, 0)
    x = torch.as_tensor(train.Preprocessor().fit(x_all).transform(x_all), dtype=torch.float32)
    y = torch.as_tensor(y_all)
    index = ep.build_subject_index(subj, y_all)
    episode = ep.sample_episode(index, np.random.default_rng(0), 3, 3)
    seen = {}
    original = model.prototypes

    def spy(z, labels):
        seen["z"], seen["y"] = z.detach().clone(), labels.clone()
        return original(z, labels)

    model.prototypes = spy
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train.train_step(model, opt, x, y, episode, 5.0)
    assert seen["z"].shape[0] == 6 == len(episode.support_idx)
    assert seen["y"].tolist() == episode.support_y.tolist()
    # support embeddings recomputed before the update (model changed by 1 step -> use a
    # fresh identical model)
    fresh = train.make_model(pcfg, 0).eval()
    expected = fresh.embed(x[torch.as_tensor(episode.support_idx)])
    assert torch.allclose(seen["z"], expected, atol=1e-6)
    query_z = fresh.embed(x[torch.as_tensor(episode.query_idx)])
    assert not any(torch.allclose(seen["z"][0], row) for row in query_z)


def test_query_labels_do_not_enter_prototypes(small_pcfg, synthetic):
    x_all, y_all, subj, _ = arrays(synthetic)
    pcfg = nodrop(small_pcfg)
    x = torch.as_tensor(train.Preprocessor().fit(x_all).transform(x_all), dtype=torch.float32)
    index = ep.build_subject_index(subj, y_all)
    episode = ep.sample_episode(index, np.random.default_rng(0), 3, 3)
    protos = []
    for flip in (False, True):
        model = train.make_model(pcfg, 0)
        original = model.prototypes
        model.prototypes = lambda z, l, o=original: (protos.append(o(z, l).detach()) or protos[-1])
        ep2 = ep.Episode(episode.support_idx, episode.support_y, episode.query_idx,
                         1 - episode.query_y if flip else episode.query_y,
                         episode.k, episode.q, episode.subjects)
        train.train_step(model, torch.optim.AdamW(model.parameters()), x,
                         torch.as_tensor(y_all), ep2, 5.0)
    assert torch.equal(protos[0], protos[1])


def test_inference_prototypes_only_from_fit_rows(small_pcfg, synthetic):
    x_all, y_all, _, _ = arrays(synthetic)
    pcfg = nodrop(small_pcfg)
    model = train.make_model(pcfg, 1)
    prep = train.Preprocessor().fit(x_all[:20])
    x_fit = torch.as_tensor(prep.transform(x_all[:20]), dtype=torch.float32)
    y_fit = torch.as_tensor(y_all[:20])
    x_eval = torch.as_tensor(prep.transform(x_all[20:30]), dtype=torch.float32)
    logits = train.score_logits(model, x_fit, y_fit, x_eval)
    # manual: prototypes from fit rows only
    model.eval()
    with torch.no_grad():
        protos, _ = gp_models.class_prototypes(model.embed(x_fit), y_fit)
        manual = model.combined_logits(model.embed(x_eval), x_eval, protos)
    assert torch.allclose(logits, manual, atol=1e-6)
    # each eval row scored alone equals scored in a batch: eval rows never feed prototypes
    for i in range(3):
        single = train.score_logits(model, x_fit, y_fit, x_eval[i:i + 1])
        assert torch.allclose(single, logits[i:i + 1], atol=1e-6)
    # a different eval set does not change the prototypes (scores of row 0 unchanged)
    shuffled = train.score_logits(model, x_fit, y_fit, torch.flip(x_eval, [0]))
    assert torch.allclose(shuffled[-1], logits[0], atol=1e-6)


# ---------------------------------------------------------------- label smoothing (D15)
def test_label_smoothing_applies_to_training_ce_only(small_pcfg, synthetic):
    x_all, y_all, subj, _ = arrays(synthetic)
    pcfg = nodrop(small_pcfg)
    x = torch.as_tensor(train.Preprocessor().fit(x_all).transform(x_all), dtype=torch.float32)
    y = torch.as_tensor(y_all)
    index = ep.build_subject_index(subj, y_all)
    episode = ep.sample_episode(index, np.random.default_rng(0), 3, 3)
    losses = {}
    for ls in (0.0, 0.1):
        model = train.make_model(pcfg, 0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses[ls] = train.train_step(model, opt, x, y, episode, 5.0, label_smoothing=ls)
    # manual loss on a fresh identical model (no dropout, so identical forward pass)
    fresh = train.make_model(pcfg, 0).train()
    sup, qry = torch.as_tensor(episode.support_idx), torch.as_tensor(episode.query_idx)
    protos = fresh.prototypes(fresh.embed(x[sup]), torch.as_tensor(episode.support_y))
    logits = fresh.combined_logits(fresh.embed(x[qry]), x[qry], protos)
    target = torch.as_tensor(episode.query_y)
    assert losses[0.0] == pytest.approx(F.cross_entropy(logits, target).item(), abs=1e-6)
    assert losses[0.1] == pytest.approx(
        F.cross_entropy(logits, target, label_smoothing=0.1).item(), abs=1e-6)
    assert losses[0.0] != pytest.approx(losses[0.1], abs=1e-6)


def test_validation_ce_is_unsmoothed(small_pcfg, synthetic):
    x_all, y_all, subj, folds = arrays(synthetic)
    tr, va = folds.outer[0]
    settings = train.settings_from_config(small_pcfg)
    assert settings.label_smoothing == 0.1
    runner = train.FitRunner(x_all[tr], y_all[tr], subj[tr], settings, small_pcfg, 0, 0, 0,
                             x_all[va], y_all[va])
    runner.train_epoch()
    prob, ce, auc = runner.evaluate()
    p1 = np.clip(prob, 1e-12, 1.0)
    manual = -np.mean(np.where(y_all[va] == 1, np.log(p1), np.log(np.clip(1 - prob, 1e-12, 1))))
    assert ce == pytest.approx(manual, abs=1e-5)


# ------------------------------------------------------------------------- inner lockstep
def inner_data(synthetic, fold=0):
    x_all, y_all, subj, folds = arrays(synthetic)
    tr = folds.outer[0][0]
    return x_all[tr], y_all[tr], subj[tr], folds.inner[0]


def lockstep(synthetic, pcfg, seed=0, splits=None, x=None, y=None, subj=None):
    xt, yt, st, inner = inner_data(synthetic)
    splits = inner if splits is None else splits
    settings = train.settings_from_config(pcfg)
    return train.run_inner_lockstep(xt if x is None else x, yt if y is None else y,
                                    st if subj is None else subj, splits, settings, pcfg,
                                    seed, 0)


def test_lockstep_picks_shared_e_star_from_smoothed_mean_curve(small_pcfg, synthetic):
    pcfg = copy.deepcopy(small_pcfg)
    pcfg["training"].update(max_epochs=8, min_epochs=3, patience=2)
    res = lockstep(synthetic, pcfg)
    assert len(res.fits) == 4
    n = len(res.fits[0].trace)
    assert all(len(f.trace) == n for f in res.fits) and res.stop_epoch == n >= 3
    mean_auc = np.array([np.nanmean([f.trace[e]["val_auc"] for f in res.fits])
                         for e in range(n)])
    smooth = np.array([mean_auc[max(0, e - 2):e + 1].mean() for e in range(n)])
    assert smooth == pytest.approx(res.smoothed_curve)
    assert res.smoothed_best_auc == pytest.approx(smooth.max())
    assert 1 <= res.e_star <= n and smooth[res.e_star - 1] == pytest.approx(smooth.max())
    for f in res.fits:
        assert [r["mean_auc"] for r in f.trace] == pytest.approx(mean_auc)
        assert [r["smoothed_auc"] for r in f.trace] == pytest.approx(smooth)
        assert f.e_star == res.e_star and f.stop_epoch == res.stop_epoch


def test_inner_oof_is_taken_at_e_star_and_model_restored(small_pcfg, synthetic):
    pcfg = copy.deepcopy(small_pcfg)
    pcfg["training"].update(max_epochs=8, min_epochs=3, patience=2)
    xt, yt, st, inner = inner_data(synthetic)
    res = lockstep(synthetic, pcfg)
    for f, (itr, iva) in zip(res.fits, inner):
        assert f.val_prob.shape == (len(iva),)
        assert f.trace[res.e_star - 1]["val_auc"] == pytest.approx(
            train._auc(yt[iva], f.val_prob))                    # AUC of the stored probs = AUC at e*
        again = train.predict_proba(f, xt[itr], yt[itr], xt[iva])
        assert np.allclose(again, f.val_prob, atol=1e-5)        # restored state reproduces them
        assert f.diag["val_auc_at_estar"] == pytest.approx(f.trace[res.e_star - 1]["val_auc"])
        assert f.diag["e_star"] == res.e_star


def test_lockstep_does_not_change_each_folds_rng_streams(small_pcfg, synthetic):
    xt, yt, st, inner = inner_data(synthetic)
    pcfg = copy.deepcopy(small_pcfg)
    pcfg["training"].update(max_epochs=2, min_epochs=2, patience=2)
    all4 = lockstep(synthetic, pcfg)
    only0 = lockstep(synthetic, pcfg, splits=inner[:1])
    for a, b in zip(all4.fits[0].trace[:2], only0.fits[0].trace[:2]):
        assert a["train_loss"] == b["train_loss"] and a["val_ce"] == b["val_ce"]
    assert all4.fits[0].trace[0]["train_loss"] != all4.fits[3].trace[0]["train_loss"]


def test_lockstep_deterministic_and_seed_sensitive(small_pcfg, synthetic):
    a, b, c = (lockstep(synthetic, small_pcfg, seed=s) for s in (0, 0, 1))
    assert all(np.array_equal(x.val_prob, y.val_prob) for x, y in zip(a.fits, b.fits))
    assert not all(np.array_equal(x.val_prob, y.val_prob) for x, y in zip(a.fits, c.fits))


def test_validation_labels_never_touch_training(small_pcfg, synthetic):
    xt, yt, st, inner = inner_data(synthetic)
    runs = []
    for flip in (False, True):
        # only fold 0 is run, so flipping its val labels must not touch its training
        ytf = yt.copy()
        if flip:
            ytf[inner[0][1]] = 1 - ytf[inner[0][1]]
        runs.append(train.run_inner_lockstep(
            xt, ytf, st, inner[:1], train.settings_from_config(small_pcfg), small_pcfg, 0, 0))
    for a, b in zip(runs[0].fits[0].trace[:2], runs[1].fits[0].trace[:2]):
        assert a["train_loss"] == b["train_loss"]               # identical training dynamics


@pytest.mark.parametrize("n_pos_subjects,expect", [(4, "fallback"), (3, "dropped"), (20, "full")])
def test_fallback_and_dropped_episodes_are_counted(small_pcfg, synthetic, n_pos_subjects, expect):
    x_all, y_all, subj, folds = arrays(synthetic)
    tr, va = folds.outer[0]
    pos_subjects = sorted(set(subj[tr][y_all[tr] == 1].tolist()))[:n_pos_subjects]
    keep = np.concatenate([tr[y_all[tr] == 0], tr[np.isin(subj[tr], pos_subjects)]])
    n_keep = len(keep)
    # train on the kept rows, validate on the (appended) validation rows
    xs = np.concatenate([x_all[keep], x_all[va]])
    ys = np.concatenate([y_all[keep], y_all[va]])
    ss = np.concatenate([subj[keep], subj[va]])
    split = [(np.arange(n_keep), np.arange(n_keep, len(xs)))]
    settings = train.settings_from_config(small_pcfg)
    res = train.run_inner_lockstep(xs, ys, ss, split, settings, small_pcfg, 0, 0)
    out = res.fits[0]
    d, n_total = out.diag, len(out.trace) * settings.episodes_per_epoch
    assert d["dropped_episodes"] + d["n_episodes_full"] + d["n_episodes_fallback"] == n_total
    if expect == "fallback":
        assert d["n_episodes_fallback"] == n_total and (d["k_eff_mean"], d["q_eff_mean"]) == (2, 2)
    elif expect == "dropped":
        assert d["dropped_episodes"] == n_total and math.isnan(d["k_eff_mean"])
        assert all(math.isnan(r["train_loss"]) for r in out.trace)
    else:
        assert d["n_episodes_full"] == n_total and (d["k_eff_mean"], d["q_eff_mean"]) == (3, 3)
    assert 0.0 <= d["embedding_collapse_fraction"] <= 1.0


# -------------------------------------------------------------------- outer fold
def run_outer(synthetic, pcfg, y=None, seed=0, keep=False):
    x_all, y_all, subj, folds = arrays(synthetic)
    y = y_all if y is None else y
    tr, te = folds.outer[0]
    return train.run_outer_fold(x_all, y, subj, tr, te, folds.inner[0], pcfg, seed, 0, keep)


def test_outer_fold_protocol_structure(small_pcfg, synthetic):
    r = run_outer(synthetic, small_pcfg, keep=True)
    assert len(r.diag_rows) == 4
    inner_rows = r.diag_rows
    assert sorted(d["inner"] for d in inner_rows) == [0, 1, 2, 3]
    assert {d["e_star"] for d in inner_rows} == {r.e_star}        # one shared e*
    assert {t["inner"] for t in r.trace_rows} == {0, 1, 2, 3}
    assert all(d["smoothed_best_auc"] == pytest.approx(r.smoothed_best_auc) for d in inner_rows)
    assert r.fold_aucs == pytest.approx([d["val_auc_at_estar"] for d in sorted(
        inner_rows, key=lambda d: d["inner"])], nan_ok=True)
    inner_trace = [t for t in r.trace_rows if t["inner"] == 0]
    assert {"mean_auc", "smoothed_auc", "lr"} <= set(inner_trace[0])
    # inner OOF covers every outer-train row once, probabilities in [0, 1]
    assert np.isfinite(r.oof).all() and r.oof.min() >= 0 and r.oof.max() <= 1
    assert r.prob_ensemble.shape == r.test_idx.shape
    assert set(r.models) == {"inner_0", "inner_1", "inner_2", "inner_3"}
    assert "state_dict" in r.models["inner_0"] and r.models["inner_0"]["epochs"] == r.e_star


def test_outer_test_labels_and_features_never_affect_anything_before_scoring(
        small_pcfg, synthetic):
    x_all, y_all, subj, folds = arrays(synthetic)
    te = folds.outer[0][1]
    base = run_outer(synthetic, small_pcfg)
    poisoned = y_all.copy()
    poisoned[te] = 1 - poisoned[te]
    other = run_outer(synthetic, small_pcfg, y=poisoned)
    assert np.array_equal(base.prob_ensemble, other.prob_ensemble)   # bit-identical
    assert np.array_equal(base.oof, other.oof)
    assert np.array_equal(base.prob_ensemble, other.prob_ensemble)
    assert all(np.array_equal(a, b) for a, b in zip(base.prob_inner, other.prob_inner))
    assert base.e_star == other.e_star and base.smoothed_best_auc == other.smoothed_best_auc
    x2 = x_all.copy()
    x2[te] += 5.0
    tr = folds.outer[0][0]
    again = train.run_outer_fold(x2, y_all, subj, tr, te, folds.inner[0], small_pcfg, 0, 0)
    assert np.array_equal(base.oof, again.oof) and base.e_star == again.e_star
    assert not np.array_equal(base.prob_ensemble, again.prob_ensemble)


def test_outer_fold_no_subject_overlap_between_fit_and_test(synthetic):
    _, _, subj, folds = arrays(synthetic)
    for tr, te in folds.outer:
        assert not set(subj[tr]) & set(subj[te])


def test_final_model_diagnostics_use_the_given_model_and_rows(real_pcfg):
    torch.manual_seed(0)
    model = train.make_model(real_pcfg, 0)
    x_tr, x_va = torch.randn(10, 125), torch.randn(6, 125)
    y_tr = torch.tensor([0, 1] * 5)
    healthy = train.final_model_diagnostics(model, x_tr, y_tr, x_va)
    assert healthy == {"embedding_collapse_fraction": 0.0, "n_zero_prototypes": 0}
    with torch.no_grad():                           # collapse every embedding
        model.encoder.trunk[3].weight.zero_()
        model.encoder.trunk[3].bias.zero_()
    before = copy.copy(model.counters)
    dead = train.final_model_diagnostics(model, x_tr, y_tr, x_va)
    assert dead == {"embedding_collapse_fraction": 1.0, "n_zero_prototypes": 2}
    assert train.final_model_diagnostics(model, x_tr, y_tr, None)["embedding_collapse_fraction"] == 1.0
    assert model.counters == before                 # trajectory counters untouched


def test_ensemble_prob_is_mean_of_inner_model_probs(small_pcfg, synthetic):
    r = run_outer(synthetic, small_pcfg)
    assert len(r.prob_inner) == 4 and all(p.shape == r.test_idx.shape for p in r.prob_inner)
    assert np.allclose(r.prob_ensemble, np.mean(np.stack(r.prob_inner), axis=0), atol=1e-12)


def test_each_inner_model_uses_only_its_own_inner_train_rows(small_pcfg, synthetic):
    """Rebuild every inner model from its saved payload; preprocessing and prototypes must come
    from that model's inner-train rows only (not the other inner folds, not the outer test)."""
    x_all, y_all, _, folds = arrays(synthetic)
    tr, te = folds.outer[0]
    r = run_outer(synthetic, small_pcfg, keep=True)
    for j, (itr, _) in enumerate(folds.inner[0]):
        payload = r.models[f"inner_{j}"]
        own = train.Preprocessor().fit(x_all[tr][itr])
        for key, value in own.state().items():
            assert np.allclose(payload["preprocessor"][key], value)
        model = train.make_model(small_pcfg, 0)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        x_fit = torch.as_tensor(own.transform(x_all[tr][itr]), dtype=torch.float32)
        y_fit = torch.as_tensor(y_all[tr][itr].astype(np.int64))
        x_ev = torch.as_tensor(own.transform(x_all[te]), dtype=torch.float32)
        manual = torch.softmax(train.score_logits(model, x_fit, y_fit, x_ev), 1)[:, 1].numpy()
        assert np.allclose(manual, r.prob_inner[j], atol=1e-6)
        # adding the other inner folds' rows to the prototype set would change the scores
        other = np.setdiff1d(np.arange(len(tr)), itr)
        x_big = torch.as_tensor(own.transform(x_all[tr]), dtype=torch.float32)
        y_big = torch.as_tensor(y_all[tr].astype(np.int64))
        wrong = torch.softmax(train.score_logits(model, x_big, y_big, x_ev), 1)[:, 1].numpy()
        assert len(other) and not np.allclose(wrong, r.prob_inner[j], atol=1e-6)
