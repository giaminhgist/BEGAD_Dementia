"""GazeProto network: family encoder, epsilon-safe embedding, prototypes, combined logits.

Input ``(B, 125)`` in canonical dictionary order: columns ``6f..6f+5`` are feature ``f``
over the 6 tasks (20 family blocks), columns ``120..124`` are the 5 common features.

The 20 family blocks ``Linear(6,4)`` are separate parameter sets; they are stored as stacked
tensors and evaluated with ``einsum`` (identical maths to 20 ``nn.Linear`` modules, much faster
on CPU). Block ``f`` writes output columns
``4f..4f+3`` of the concatenated embedding, so blocks cannot see each other's inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-8


@dataclass
class Counters:
    """Cumulative diagnostics for one fit (reset with :meth:`reset`)."""

    n_embeddings: int = 0
    n_collapsed: int = 0
    n_prototypes: int = 0
    n_zero_prototypes: int = 0

    def reset(self) -> None:
        self.n_embeddings = self.n_collapsed = 0
        self.n_prototypes = self.n_zero_prototypes = 0

    @property
    def collapse_fraction(self) -> float:
        return self.n_collapsed / self.n_embeddings if self.n_embeddings else 0.0


def embed_with_norm(v: torch.Tensor, eps: float = EPS) -> tuple[torch.Tensor, int]:
    """``z = v / max(||v||, eps)``; rows with ``||v|| < eps`` become exactly 0.

    Returns ``(z, n_collapsed)``. The norm is computed on a masked square so the backward
    pass never sees ``sqrt(0)``.
    """
    sq = (v * v).sum(dim=-1, keepdim=True)
    collapsed = sq < eps * eps
    safe = torch.where(collapsed, torch.ones_like(sq), sq)
    z = torch.where(collapsed, torch.zeros_like(v), v / torch.sqrt(safe))
    return z, int(collapsed.sum().item())


def class_prototypes(z: torch.Tensor, y: torch.Tensor, n_classes: int = 2,
                     eps: float = EPS) -> tuple[torch.Tensor, int]:
    """Normalised per-class mean of ``z``; an empty or cancelling class gives a zero row.

    Returns ``(P, n_zero_prototypes)`` with ``P`` of shape ``(n_classes, d)``.
    """
    means = []
    for c in range(n_classes):
        mask = y == c
        if bool(mask.any()):
            means.append(z[mask].mean(dim=0))
        else:
            means.append(torch.zeros(z.shape[1], dtype=z.dtype, device=z.device))
    protos, n_zero = embed_with_norm(torch.stack(means), eps)
    return protos, n_zero


def _linear_init(shape: tuple[int, ...], fan_in: int) -> torch.Tensor:
    bound = 1.0 / math.sqrt(fan_in)  # nn.Linear default (kaiming_uniform a=sqrt(5))
    return torch.empty(shape).uniform_(-bound, bound)


class FamilyEncoder(nn.Module):
    """20 independent family blocks, a common block, and the shared trunk to the embedding."""

    def __init__(self, enc: Mapping[str, Any]):
        super().__init__()
        self.n_family = int(enc["n_family"])
        self.family_size = int(enc["family_size"])
        self.n_common = int(enc["n_common"])
        self.d_family, self.d_common = int(enc["d_family"]), int(enc["d_common"])
        p = float(enc["dropout"])
        self.n_features = self.n_family * self.family_size + self.n_common
        f, s = self.n_family, self.family_size
        self.w1 = nn.Parameter(_linear_init((f, s, self.d_family), s))
        self.b1 = nn.Parameter(_linear_init((f, self.d_family), s))
        self.common = nn.Linear(self.n_common, self.d_common)
        concat = f * self.d_family + self.d_common
        h1, h2 = (int(h) for h in enc["hidden"])
        self.trunk = nn.Sequential(
            nn.Linear(concat, h1), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.ReLU())
        self.embed_dim = h2

    def family_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 20*d_family)``: block ``f`` occupies columns ``d_family*f ..``."""
        n_fam_cols = self.n_family * self.family_size
        xf = x[:, :n_fam_cols].reshape(x.shape[0], self.n_family, self.family_size)
        h = torch.einsum("bfi,fih->bfh", xf, self.w1) + self.b1
        return h.reshape(x.shape[0], -1)

    def concat_features(self, x: torch.Tensor) -> torch.Tensor:
        n_fam_cols = self.n_family * self.family_size
        return torch.cat([self.family_outputs(x), self.common(x[:, n_fam_cols:])], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(self.concat_features(x))


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class GazeProtoNet(nn.Module):
    """Encoder + bounded temperature + softplus alpha + optional direct FNN path."""

    def __init__(self, enc: Mapping[str, Any], temperature_init: float = 0.3,
                 temperature_bounds: tuple[float, float] = (0.25, 1.0),
                 alpha_init: float = 0.5):
        super().__init__()
        self.encoder = FamilyEncoder(enc)
        self.tau_lo, self.tau_hi = float(temperature_bounds[0]), float(temperature_bounds[1])
        if not self.tau_lo < temperature_init < self.tau_hi:
            raise ValueError("temperature_init must lie strictly inside the bounds")
        frac = (temperature_init - self.tau_lo) / (self.tau_hi - self.tau_lo)
        self.raw_tau = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac))))
        self.raw_alpha = nn.Parameter(torch.tensor(inverse_softplus(float(alpha_init))))
        self.linear_skip = bool(enc.get("linear_skip", True))
        if self.linear_skip:
            self.direct = nn.Linear(self.encoder.n_features, 2)
        self.counters = Counters()

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_lo + (self.tau_hi - self.tau_lo) * torch.sigmoid(self.raw_tau)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Unit-norm embeddings (zero rows for collapsed vectors, counted)."""
        z, n_collapsed = embed_with_norm(self.encoder(x))
        self.counters.n_embeddings += int(z.shape[0])
        self.counters.n_collapsed += n_collapsed
        return z

    def prototypes(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Class prototypes from exactly the rows passed in (caller chooses which)."""
        protos, n_zero = class_prototypes(z, y)
        self.counters.n_prototypes += int(protos.shape[0])
        self.counters.n_zero_prototypes += n_zero
        return protos

    def combined_logits(self, z: torch.Tensor, x: torch.Tensor,
                        protos: torch.Tensor) -> torch.Tensor:
        """``z @ P^T / tau + alpha * direct(x)`` (direct term omitted without the skip)."""
        logits = (z @ protos.T) / self.tau
        if self.linear_skip:
            logits = logits + self.alpha * self.direct(x)
        return logits
