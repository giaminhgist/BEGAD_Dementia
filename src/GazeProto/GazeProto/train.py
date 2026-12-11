"""Episodic training, lockstep epoch selection, inner-fold fits and the outer-fold protocol.

Protocol per (seed, outer fold): one fixed config. The 4 inner fits train in
lockstep, epoch by epoch; after each epoch the 4 validation AUCs are averaged and smoothed with
a trailing mean. Training stops when ``epoch >= min_epochs`` and the smoothed curve has not
strictly improved for ``patience`` epochs. The shared ``e*`` is the argmax of the smoothed curve
(ties: smaller mean val CE, then earlier epoch). Inner out-of-fold probabilities (for the
thresholds) are each fold's validation probabilities at ``e*``; the outer-test rows are scored
by the mean probability of the 4 inner models, each at ``e*``.

Labels of the outer-test rows are never read here: ``y`` is only indexed by training rows.
"""
from __future__ import annotations

import contextlib
import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from . import episodes as ep
from .models import GazeProtoNet, class_prototypes, embed_with_norm


# ----------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class TrainSettings:
    lr: float
    weight_decay: float
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    max_epochs: int = 200
    patience: int = 15
    min_epochs: int = 20
    smoothing_window: int = 3
    episodes_per_epoch: int = 20
    grad_clip: float = 5.0
    schedule: tuple[tuple[int, int], ...] = field(
        default_factory=lambda: tuple(ep.build_schedule(12, 16, 4, 8)))
    max_retries: int = 20

    @property
    def warmup_steps(self) -> int:
        return self.warmup_epochs * self.episodes_per_epoch


def settings_from_config(pcfg: Mapping[str, Any]) -> TrainSettings:
    tr, epi = pcfg["training"], pcfg["episode"]
    return TrainSettings(
        lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
        warmup_epochs=int(tr["warmup_epochs"]), label_smoothing=float(tr["label_smoothing"]),
        max_epochs=int(tr["max_epochs"]), patience=int(tr["patience"]),
        min_epochs=int(tr["min_epochs"]), smoothing_window=int(tr["smoothing_window"]),
        episodes_per_epoch=int(epi["episodes_per_epoch"]),
        grad_clip=float(tr["grad_clip"]),
        schedule=tuple(ep.build_schedule(epi["k_support"], epi["q_query"], epi["q_min"],
                                         epi["k_min"])),
        max_retries=int(epi["max_retries"]))


def lr_at_step(step: int, lr: float, warmup_steps: int) -> float:
    """Learning rate of the (0-based) optimizer step: linear ramp to ``lr``, then constant."""
    if warmup_steps <= 0 or step + 1 >= warmup_steps:
        return lr
    return lr * (step + 1) / warmup_steps


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_seeds(seed: int, outer: int, inner: int) -> tuple[int, np.random.SeedSequence]:
    """Torch seed and sampler stream for one fit, a function of (seed, outer, inner) only."""
    seq = np.random.SeedSequence([int(seed), int(outer), int(inner) + 1])
    return int(seq.generate_state(1)[0]), seq


# ----------------------------------------------------------------------- preprocessing
class Preprocessor:
    """Median imputation (all-missing column -> 0) then standardisation, fit on train rows."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()

    def fit(self, x: np.ndarray) -> "Preprocessor":
        self.scaler.fit(self.imputer.fit_transform(x))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self.imputer.transform(x))

    def state(self) -> dict[str, np.ndarray]:
        return {"imputer_median": self.imputer.statistics_, "scaler_mean": self.scaler.mean_,
                "scaler_scale": self.scaler.scale_}


def _tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


# ----------------------------------------------------------------- lockstep selector
_TOL = 1e-12


class LockstepSelector:
    """Shared-epoch selection from per-epoch fold AUCs / CEs (epochs are 1-based).

    ``mean_auc`` = mean over folds (NaN folds ignored); ``smoothed`` = trailing mean of the last
    ``window`` mean AUCs (fewer at the start). A strict improvement of ``smoothed`` resets
    ``bad``; stop when ``epoch >= min_epochs`` and ``bad >= patience``.
    """

    def __init__(self, patience: int = 15, min_epochs: int = 20, window: int = 3):
        self.patience, self.min_epochs, self.window = patience, min_epochs, window
        self.mean_auc: list[float] = []
        self.smoothed: list[float] = []
        self.mean_ce: list[float] = []
        self.best = -math.inf
        self.bad = 0

    @staticmethod
    def _nanmean(values) -> float:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    def update(self, fold_aucs, fold_ces) -> None:
        self.mean_auc.append(self._nanmean(fold_aucs))
        self.mean_ce.append(self._nanmean(fold_ces))
        self.smoothed.append(self._nanmean(self.mean_auc[-self.window:]))
        value = self.smoothed[-1]
        if np.isfinite(value) and (not np.isfinite(self.best) or value > self.best + _TOL):
            self.best, self.bad = value, 0
        else:
            self.bad += 1

    def should_stop(self, epoch: int) -> bool:
        return epoch >= self.min_epochs and self.bad >= self.patience

    def e_star(self) -> int:
        sm = np.array([v if np.isfinite(v) else -np.inf for v in self.smoothed])
        best = sm.max()
        cand = np.flatnonzero(sm >= best - _TOL)
        ce = np.array([self.mean_ce[i] if np.isfinite(self.mean_ce[i]) else np.inf
                       for i in cand])
        return int(cand[np.flatnonzero(ce <= ce.min() + _TOL)[0]]) + 1


# ------------------------------------------------------------------------ model + steps
def make_model(pcfg: Mapping[str, Any], torch_seed: int) -> GazeProtoNet:
    torch.manual_seed(torch_seed)
    return GazeProtoNet(pcfg["encoder"], float(pcfg["temperature_init"]),
                          tuple(pcfg["temperature_bounds"]), float(pcfg["alpha_init"]))


def train_step(model: GazeProtoNet, optimizer: torch.optim.Optimizer, x: torch.Tensor,
               y: torch.Tensor, episode: ep.Episode, grad_clip: float, label_smoothing: float = 0.0) -> float:
    """One AdamW step on one episode: prototypes from the support rows only, CE on query
    (label-smoothed when ``label_smoothing > 0``)."""
    model.train()
    support = torch.as_tensor(episode.support_idx)
    query = torch.as_tensor(episode.query_idx)
    z = model.embed(x[torch.cat([support, query])])
    z_support, z_query = z[:len(support)], z[len(support):]
    protos = model.prototypes(z_support, torch.as_tensor(episode.support_y))
    logits = model.combined_logits(z_query, x[query], protos)
    loss = F.cross_entropy(logits, torch.as_tensor(episode.query_y),
                           label_smoothing=label_smoothing)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def score_logits(model: GazeProtoNet, x_fit: torch.Tensor, y_fit: torch.Tensor,
                 x_eval: torch.Tensor) -> torch.Tensor:
    """Eval-mode logits; prototypes come from all rows of the fit's training set only."""
    model.eval()
    protos = model.prototypes(model.embed(x_fit), y_fit)
    return model.combined_logits(model.embed(x_eval), x_eval, protos)


@torch.no_grad()
def final_model_diagnostics(model: GazeProtoNet, x_train: torch.Tensor,
                            y_train: torch.Tensor, x_val: torch.Tensor | None) -> dict[str, Any]:
    """Collapse diagnostics of the model as it is returned (restored to e*).

    Eval mode, one pass over the fit's training rows plus the validation rows (``x_val`` may
    be None to use the training rows only). ``embedding_collapse_fraction`` is the share of those rows with a collapsed
    embedding; ``n_zero_prototypes`` counts zero class prototypes among the two prototypes
    built from the training rows. Does not touch ``model.counters``.
    """
    model.eval()
    z_train, n_collapsed = embed_with_norm(model.encoder(x_train))
    n_rows = int(z_train.shape[0])
    if x_val is not None:
        z_val, n_val = embed_with_norm(model.encoder(x_val))
        n_collapsed += n_val
        n_rows += int(z_val.shape[0])
    _, n_zero = class_prototypes(z_train, y_train)
    return {"embedding_collapse_fraction": n_collapsed / n_rows if n_rows else 0.0,
            "n_zero_prototypes": int(n_zero)}


def _auc(y: np.ndarray, prob: np.ndarray) -> float:
    return float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float("nan")




# --------------------------------------------------------------------------- one fit
class FitRunner:
    """One episodic fit that can be advanced epoch by epoch (so fits can run in lockstep).

    Each runner keeps its own torch RNG state (dropout, init) and numpy episode stream, swapped
    in only while it trains, so interleaving runners never changes any runner's random streams.
    """

    def __init__(self, x_train_raw: np.ndarray, y_train: np.ndarray, subject_train: np.ndarray,
                 settings: TrainSettings, pcfg: Mapping[str, Any], seed: int, outer: int,
                 inner: int, x_val_raw: np.ndarray | None = None,
                 y_val: np.ndarray | None = None):
        self.settings = settings
        torch_seed, seq = fit_seeds(seed, outer, inner)
        self.rng = np.random.default_rng(seq)
        self.model = make_model(pcfg, torch_seed)
        self._torch_state = torch.get_rng_state()
        self.prep = Preprocessor().fit(x_train_raw)
        self.x_train = _tensor(self.prep.transform(x_train_raw))
        self.y_train = np.asarray(y_train).astype(np.int64)
        self.y_train_t = torch.as_tensor(self.y_train)
        self.x_val = _tensor(self.prep.transform(x_val_raw)) if x_val_raw is not None else None
        self.y_val = None if y_val is None else np.asarray(y_val).astype(np.int64)
        self.index = ep.build_subject_index(subject_train, self.y_train)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings.lr,
                                           weight_decay=settings.weight_decay)
        self.step_lrs: list[float] = []
        self.steps_by_kq: dict[tuple[int, int], int] = {}
        self.dropped = 0
        self.trace: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []   # per epoch: prob, state, tau, alpha, auc, ce

    @contextlib.contextmanager
    def _own_rng(self):
        outer_state = torch.get_rng_state()
        torch.set_rng_state(self._torch_state)
        try:
            yield
        finally:
            self._torch_state = torch.get_rng_state()
            torch.set_rng_state(outer_state)

    def train_epoch(self) -> dict[str, Any]:
        s = self.settings
        losses, n_dropped = [], 0
        with self._own_rng():
            for _ in range(s.episodes_per_epoch):
                episode = ep.sample_episode_with_fallback(
                    self.index, self.rng, s.schedule, s.max_retries)
                if episode is None:
                    n_dropped += 1
                    continue
                lr = lr_at_step(len(self.step_lrs), s.lr, s.warmup_steps)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.step_lrs.append(lr)
                kq = (episode.k, episode.q)
                self.steps_by_kq[kq] = self.steps_by_kq.get(kq, 0) + 1
                losses.append(train_step(self.model, self.optimizer, self.x_train,
                                         self.y_train_t, episode, s.grad_clip,
                                         s.label_smoothing))
        self.dropped += n_dropped
        row = {"epoch": len(self.trace) + 1,
               "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "val_auc": float("nan"), "val_ce": float("nan"),
               "mean_auc": float("nan"), "smoothed_auc": float("nan"),
               "lr": self.step_lrs[-1] if self.step_lrs else float("nan"),
               "tau": float(self.model.tau.item()), "alpha": float(self.model.alpha.item()),
               "n_dropped": n_dropped}
        self.trace.append(row)
        return row

    def evaluate(self) -> tuple[np.ndarray, float, float]:
        """Validation probabilities, UNSMOOTHED CE and AUC (prototypes from training rows)."""
        logits = score_logits(self.model, self.x_train, self.y_train_t, self.x_val)
        prob = torch.softmax(logits, dim=1)[:, 1].numpy()
        ce = float(F.cross_entropy(logits, torch.as_tensor(self.y_val)).item())
        return prob, ce, _auc(self.y_val, prob)

    def record_validation(self) -> float:
        """Evaluate after the epoch just trained; snapshot state and probabilities."""
        prob, ce, auc = self.evaluate()
        row = self.trace[-1]
        row["val_auc"], row["val_ce"] = auc, ce
        self.history.append({"prob": prob, "auc": auc, "ce": ce,
                             "state": copy.deepcopy(self.model.state_dict()),
                             "tau": row["tau"], "alpha": row["alpha"]})
        return auc

    def outcome(self, e_star: int, stop_epoch: int, smoothed_best_auc: float) -> "FitOutcome":
        """Restore the state at ``e*`` (validated fits) and collect the diagnostics."""
        if self.history:
            snap = self.history[e_star - 1]
            self.model.load_state_dict(snap["state"])
            val_prob, auc, ce = snap["prob"], snap["auc"], snap["ce"]
            tau, alpha = snap["tau"], snap["alpha"]
        else:
            val_prob, auc, ce = None, float("nan"), float("nan")
            tau, alpha = self.trace[-1]["tau"], self.trace[-1]["alpha"]
        n_steps = sum(self.steps_by_kq.values())
        full = self.steps_by_kq.get(self.settings.schedule[0], 0)
        c = self.model.counters
        diag = {
            "e_star": e_star, "stop_epoch": stop_epoch, "smoothed_best_auc": smoothed_best_auc,
            "val_auc_at_estar": auc, "best_val_ce": ce, "tau": tau, "alpha": alpha,
            "k_eff_mean": (sum(k * n for (k, _), n in self.steps_by_kq.items()) / n_steps
                           if n_steps else float("nan")),
            "q_eff_mean": (sum(q * n for (_, q), n in self.steps_by_kq.items()) / n_steps
                           if n_steps else float("nan")),
            "n_episodes_full": full, "n_episodes_fallback": n_steps - full,
            "dropped_episodes": self.dropped,
            **final_model_diagnostics(self.model, self.x_train, self.y_train_t, self.x_val),
            "embedding_collapse_fraction_train_total": c.collapse_fraction,
            "n_zero_prototypes_train_total": c.n_zero_prototypes,
            "n_train_subjects": self.index.n_subjects, "n_mixed_subjects": len(self.index.mixed),
        }
        return FitOutcome(self.model, e_star, stop_epoch, val_prob, self.trace, diag, self.prep)


@dataclass
class FitOutcome:
    model: GazeProtoNet
    e_star: int
    stop_epoch: int
    val_prob: np.ndarray | None         # val probabilities at e* (validated fits)
    trace: list[dict[str, Any]]
    diag: dict[str, Any]
    preprocessor: Preprocessor


@dataclass
class InnerResult:
    fits: list[FitOutcome]
    e_star: int
    stop_epoch: int
    smoothed_best_auc: float
    smoothed_curve: list[float]
    mean_auc_curve: list[float]
    fold_aucs: list[float]              # each fold's val AUC at e*


def run_inner_lockstep(x_train_raw: np.ndarray, y_train: np.ndarray, subject_train: np.ndarray,
                       inner_splits: Sequence[tuple[np.ndarray, np.ndarray]],
                       settings: TrainSettings, pcfg: Mapping[str, Any], seed: int,
                       outer: int) -> InnerResult:
    """Train every inner fit one epoch at a time and pick the shared ``e*``."""
    y_train = np.asarray(y_train)
    runners = [FitRunner(x_train_raw[itr], y_train[itr], subject_train[itr], settings, pcfg,
                         seed, outer, j, x_train_raw[iva], y_train[iva])
               for j, (itr, iva) in enumerate(inner_splits)]
    selector = LockstepSelector(settings.patience, settings.min_epochs,
                                settings.smoothing_window)
    stop_epoch = settings.max_epochs
    for epoch in range(1, settings.max_epochs + 1):
        for r in runners:
            r.train_epoch()
        aucs = [r.record_validation() for r in runners]
        selector.update(aucs, [r.history[-1]["ce"] for r in runners])
        for r in runners:
            r.trace[-1]["mean_auc"] = selector.mean_auc[-1]
            r.trace[-1]["smoothed_auc"] = selector.smoothed[-1]
        if selector.should_stop(epoch):
            stop_epoch = epoch
            break
    e_star = selector.e_star()
    best = selector.smoothed[e_star - 1]
    fits = [r.outcome(e_star, stop_epoch, best) for r in runners]
    return InnerResult(fits, e_star, stop_epoch, best, list(selector.smoothed),
                       list(selector.mean_auc), [r.history[e_star - 1]["auc"] for r in runners])


def predict_proba(outcome: FitOutcome, x_train_raw: np.ndarray, y_train: np.ndarray,
                  x_eval_raw: np.ndarray) -> np.ndarray:
    """Class-1 probability; prototypes from all of ``x_train_raw`` (the fit's training rows)."""
    prep = outcome.preprocessor
    logits = score_logits(outcome.model, _tensor(prep.transform(x_train_raw)),
                          torch.as_tensor(np.asarray(y_train).astype(np.int64)),
                          _tensor(prep.transform(x_eval_raw)))
    return torch.softmax(logits, dim=1)[:, 1].numpy()


# ----------------------------------------------------------------------- outer fold
@dataclass
class OuterResult:
    seed: int
    outer: int
    test_idx: np.ndarray
    oof: np.ndarray                      # aligned with train_idx; each fold's probs at e*
    train_idx: np.ndarray
    lr: float
    weight_decay: float
    e_star: int
    stop_epoch: int
    smoothed_best_auc: float
    fold_aucs: list[float]
    diag_rows: list[dict[str, Any]]
    trace_rows: list[dict[str, Any]]
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    # mean of the 4 inner models' test probabilities, each model at e*
    # with its own preprocessing and prototypes from its own inner-train rows
    prob_ensemble: np.ndarray = field(default_factory=lambda: np.empty(0))
    prob_inner: list[np.ndarray] = field(default_factory=list)


def _model_payload(outcome: FitOutcome, settings: TrainSettings) -> dict[str, Any]:
    return {"state_dict": {k: v.clone() for k, v in outcome.model.state_dict().items()},
            "preprocessor": outcome.preprocessor.state(), "lr": settings.lr,
            "weight_decay": settings.weight_decay, "epochs": outcome.e_star,
            "tau": float(outcome.model.tau.item()), "alpha": float(outcome.model.alpha.item())}


def run_outer_fold(x: np.ndarray, y: np.ndarray, subject_ids: np.ndarray,
                   train_idx: np.ndarray, test_idx: np.ndarray,
                   inner_splits: Sequence[tuple[np.ndarray, np.ndarray]],
                   pcfg: Mapping[str, Any], seed: int, outer: int,
                   keep_models: bool = False) -> OuterResult:
    """Nested protocol for one (seed, outer fold). ``y`` is read at ``train_idx`` only."""
    settings = settings_from_config(pcfg)
    x_tr_all, y_tr_all = x[train_idx], np.asarray(y)[train_idx]
    subj_tr_all = np.asarray(subject_ids)[train_idx]
    base = {"seed": seed, "outer": outer, "lr": settings.lr,
            "weight_decay": settings.weight_decay}
    started = time.perf_counter()
    inner = run_inner_lockstep(x_tr_all, y_tr_all, subj_tr_all, inner_splits, settings, pcfg,
                               seed, outer)
    inner_seconds = (time.perf_counter() - started) / max(len(inner.fits), 1)
    diag_rows, trace_rows = [], []
    oof = np.full(len(train_idx), np.nan)
    for j, (outcome, (_, inner_val)) in enumerate(zip(inner.fits, inner_splits)):
        oof[inner_val] = outcome.val_prob
        diag_rows.append({**base, "inner": j, **outcome.diag,
                          "seconds": inner_seconds})
        trace_rows.extend({**base, "inner": j, **row} for row in outcome.trace)
    prob_inner = [predict_proba(outcome, x_tr_all[itr], y_tr_all[itr], x[test_idx])
                  for outcome, (itr, _) in zip(inner.fits, inner_splits)]
    prob_ensemble = np.mean(np.stack(prob_inner), axis=0)
    models = {}
    if keep_models:
        for j, outcome in enumerate(inner.fits):
            models[f"inner_{j}"] = _model_payload(outcome, settings)
    return OuterResult(
        seed=seed, outer=outer, test_idx=np.asarray(test_idx), oof=oof,
        train_idx=np.asarray(train_idx), lr=settings.lr, weight_decay=settings.weight_decay,
        e_star=inner.e_star, stop_epoch=inner.stop_epoch,
        smoothed_best_auc=inner.smoothed_best_auc, fold_aucs=inner.fold_aucs,
        diag_rows=diag_rows, trace_rows=trace_rows, models=models,
        prob_ensemble=prob_ensemble, prob_inner=prob_inner)
