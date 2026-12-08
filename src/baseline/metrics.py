"""Metrics, Youden thresholds and the subject-cluster bootstrap.

A prediction is positive when ``prob >= threshold``. Both threshold rules break equal-J
ties towards the higher threshold (the constrained rule first by specificity, which moves
in the same direction). The bootstrap is conditional on the fitted out-of-fold
predictions: it does not refit models or resample CV splits.

The bootstrap strata are subjects who are CN in every session versus subjects with at
least one case (MCI or AD) session; the stored key is ``ever_mci`` for parity with the
reference artifact schema.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

METRICS = ("auc", "acc", "sen", "spec")
PREDICTIVE_VALUES = ("ppv", "npv")  # appended after METRICS
ALL_METRICS = METRICS + PREDICTIVE_VALUES
CI_PERCENTILES = (2.5, 97.5)
BOOT_METHOD = "subject_cluster_bootstrap_seedmean_stratified"
VAL_METHOD = "t_nominal_descriptive"

Draws = dict[str, Any]


def youden_threshold(y_true, prob) -> float:
    """Threshold maximising Youden's J over every unique observed probability.

    J is ranked by its exact integer numerator ``TP * n_neg - FP * n_pos``; ties go to the
    higher threshold. If J <= 0 at the optimum, or only one class is present, the next float
    above ``max(prob)`` ("predict nobody positive") is returned.
    """
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    if len(prob) == 0:
        raise ValueError("at least one sample is required")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float(np.nextafter(np.max(prob), np.inf))
    best_numerator = -np.inf
    best_threshold = np.nan
    for threshold in np.unique(prob)[::-1]:  # descending: strict > keeps the higher threshold
        y_pred = prob >= threshold
        tp = int((y_pred & (y == 1)).sum())
        fp = int((y_pred & (y == 0)).sum())
        numerator = tp * n_neg - fp * n_pos
        if numerator > best_numerator:
            best_numerator = numerator
            best_threshold = threshold
    if best_numerator <= 0:
        return float(np.nextafter(np.max(prob), np.inf))
    return float(best_threshold)


def threshold_stats(y_true, prob, threshold: float) -> tuple[float, float, float]:
    """Sensitivity, specificity and J at one threshold; NaN for an absent class."""
    y = np.asarray(y_true).astype(int)
    y_pred = np.asarray(prob, dtype=float) >= threshold
    sen = float(y_pred[y == 1].mean()) if (y == 1).any() else np.nan
    spec = float((~y_pred[y == 0]).mean()) if (y == 0).any() else np.nan
    j = sen + spec - 1.0 if np.isfinite(sen) and np.isfinite(spec) else np.nan
    return sen, spec, j


def constrained_youden_threshold(y_true, prob, sen_min: float, spec_min: float
                                 ) -> tuple[float, bool]:
    """Highest-J threshold with ``Sen >= sen_min`` and ``Spec >= spec_min``.

    Floors are compared exactly as ``Fraction(str(floor))``; candidates are ranked by
    (J, specificity, threshold). Rows with non-finite probabilities are dropped first.
    Without a feasible candidate the unconstrained Youden threshold is returned with
    ``feasible=False``; with one class (or no rows) ``(min(prob) or nan, False)``.
    """
    prob = np.asarray(prob, dtype=float)
    finite = np.isfinite(prob)
    y = np.asarray(y_true)[finite].astype(int)
    prob = prob[finite]
    if len(prob) == 0 or not (y == 1).any() or not (y == 0).any():
        return (float(np.min(prob)) if len(prob) else np.nan), False

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    sen_floor = Fraction(str(sen_min))
    spec_floor = Fraction(str(spec_min))
    best: tuple[int, int, float] | None = None
    for threshold in np.unique(prob):
        y_pred = prob >= threshold
        tp = int((y_pred & (y == 1)).sum())
        tn = int(((~y_pred) & (y == 0)).sum())
        if tp * sen_floor.denominator < n_pos * sen_floor.numerator:
            continue
        if tn * spec_floor.denominator < n_neg * spec_floor.numerator:
            continue
        candidate = (tp * n_neg + tn * n_pos - n_pos * n_neg, tn, threshold)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return float(youden_threshold(y, prob)), False
    return float(best[2]), True


def _classification_metrics(y_true, prob, y_pred) -> dict[str, float]:
    """Pooled AUC/accuracy/sensitivity/specificity/PPV/NPV for precomputed predictions."""
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = np.asarray(y_pred)
    n = len(y)
    if n == 0:
        return {name: np.nan for name in ALL_METRICS}
    tp = int(((y_pred == 1) & (y == 1)).sum())
    tn = int(((y_pred == 0) & (y == 0)).sum())
    fp = int(((y_pred == 1) & (y == 0)).sum())
    fn = int(((y_pred == 0) & (y == 1)).sum())
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return {
        "auc": float(roc_auc_score(y, prob)) if n_pos and n_neg else np.nan,
        "acc": (tp + tn) / n,
        "sen": tp / n_pos if n_pos else np.nan,
        "spec": tn / n_neg if n_neg else np.nan,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
    }


def per_seed_metrics(y_true, prob, y_pred, seeds, variants
                     ) -> dict[tuple[int, str], dict[str, float]]:
    """Metrics for each observed ``(seed, variant)`` group; variants are never pooled."""
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = np.asarray(y_pred).astype(int)
    seeds = np.asarray(seeds).astype(np.int64)
    variants = np.asarray(variants).astype(str)
    out: dict[tuple[int, str], dict[str, float]] = {}
    for seed in np.unique(seeds):
        seed_rows = seeds == seed
        for variant in np.unique(variants[seed_rows]):
            rows = seed_rows & (variants == variant)
            out[(int(seed), str(variant))] = _classification_metrics(
                y[rows], prob[rows], y_pred[rows])
    return out


def make_bootstrap_draws(subjects, ever_mci, n_boot: int, seed: int) -> Draws:
    """Subject-cluster draws stratified by ever-case versus CN-only subjects.

    Each replicate resamples every stratum (CN-only first, then ever-case) with replacement
    from ``default_rng(seed)``; ``counts[b, i]`` (int16) is how often subject ``i`` appears
    in replicate ``b``. Built once per experiment and reused for every model and seed.
    """
    subjects = np.asarray(subjects).astype(str)
    ever = np.asarray(ever_mci, dtype=bool)
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, len(subjects)), dtype=np.int16)
    for stratum in (np.flatnonzero(~ever), np.flatnonzero(ever)):
        if len(stratum) == 0:
            continue
        picks = rng.integers(0, len(stratum), size=(n_boot, len(stratum)))
        for draw in range(n_boot):
            counts[draw, stratum] = np.bincount(picks[draw], minlength=len(stratum))
    return {"subjects": subjects, "ever_mci": ever, "counts": counts, "rng_seed": int(seed)}


def draws_from_predictions(subject_ids, y_true, n_boot: int, seed: int) -> Draws:
    """Draws over lexicographically sorted subjects; ever-case if any session has y = 1."""
    subjects, inverse = np.unique(np.asarray(subject_ids).astype(str), return_inverse=True)
    ever_mci = np.zeros(len(subjects), dtype=bool)
    np.logical_or.at(ever_mci, inverse, np.asarray(y_true).astype(int) == 1)
    return make_bootstrap_draws(subjects, ever_mci, n_boot, seed)


def save_bootstrap_draws(draws: Draws, path) -> None:
    np.savez_compressed(path, subjects=draws["subjects"], ever_mci=draws["ever_mci"],
                        counts=draws["counts"], rng_seed=np.int64(draws["rng_seed"]))


def _draw_metric(metric: str, y_true, prob, y_pred, weights) -> np.ndarray:
    """One metric per bootstrap replicate for one seed, rows weighted by subject draws."""
    positive = y_true == 1
    weights_pos = weights[:, positive]
    weights_neg = weights[:, ~positive]
    total_pos = weights_pos.sum(axis=1)
    total_neg = weights_neg.sum(axis=1)
    valid = (total_pos > 0) & (total_neg > 0)
    if metric in PREDICTIVE_VALUES:
        # Weighted TP/FP/TN/FN; undefined (NaN) when nothing is predicted positive/negative.
        called_pos = y_pred == 1
        tp = weights_pos @ called_pos[positive]
        fp = weights_neg @ called_pos[~positive]
        tn = weights_neg @ ~called_pos[~positive]
        fn = weights_pos @ ~called_pos[positive]
        numerator, denominator = (tp, tp + fp) if metric == "ppv" else (tn, tn + fn)
        with np.errstate(invalid="ignore", divide="ignore"):
            values = numerator / denominator
        return np.where(denominator > 0, values, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        if metric == "auc":
            p_pos = prob[positive][:, None]
            p_neg = prob[~positive][None, :]
            pair_score = (p_pos > p_neg) + 0.5 * (p_pos == p_neg)
            values = ((weights_pos @ pair_score) * weights_neg).sum(axis=1) / (
                total_pos * total_neg)
        elif metric == "acc":
            values = weights @ (y_pred == y_true).astype(float) / weights.sum(axis=1)
        elif metric == "sen":
            values = weights_pos @ (y_pred[positive] == 1) / total_pos
        elif metric == "spec":
            values = weights_neg @ (y_pred[~positive] == 0) / total_neg
        else:
            raise ValueError(f"unknown metric {metric!r}; expected one of {ALL_METRICS}")
    # Replicates that draw only one outcome class have no defined metric.
    return np.where(valid, values, np.nan)


def _nanmean(values) -> float:
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    return float(array[finite].mean()) if finite.any() else np.nan


def bootstrap_seed_mean_ci(y_true, prob, y_pred, seeds, subject_ids, draws: Draws,
                           metric: str = "auc") -> dict[str, Any]:
    """Percentile CI of the per-seed mean metric under the subject-cluster bootstrap.

    Pass rows of one threshold variant only. Each replicate recomputes the metric per seed
    with rows weighted by subject draw counts and averages over seeds; replicates where any
    seed is undefined are dropped. ``mean`` is the observed seed mean (NaN seeds skipped).
    """
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = np.asarray(y_pred).astype(int)
    seeds = np.asarray(seeds).astype(np.int64)
    subject_array = np.asarray(subject_ids).astype(str)
    subjects = np.asarray(draws["subjects"]).astype(str)
    assert set(subjects.tolist()) == set(subject_array.tolist()), "draws/predictions subjects differ"
    position = {subject: index for index, subject in enumerate(subjects.tolist())}
    row_index = np.array([position[s] for s in subject_array.tolist()], dtype=np.intp)
    weights = np.asarray(draws["counts"])[:, row_index].astype(float)

    observed, per_seed_draws = [], []
    for seed in np.unique(seeds):
        rows = seeds == seed
        observed.append(_classification_metrics(y[rows], prob[rows], y_pred[rows])[metric])
        per_seed_draws.append(
            _draw_metric(metric, y[rows], prob[rows], y_pred[rows], weights[:, rows]))
    seed_mean_draws = np.mean(np.vstack(per_seed_draws), axis=0)
    valid = np.isfinite(seed_mean_draws)
    if valid.any():
        ci_low, ci_high = np.percentile(seed_mean_draws[valid], CI_PERCENTILES)
    else:
        ci_low = ci_high = np.nan
    return {
        "metric": metric,
        "mean": _nanmean(observed),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_method": BOOT_METHOD,
        "n_draws": int(valid.sum()),
        "n_seeds": len(observed),
    }
