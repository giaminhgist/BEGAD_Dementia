"""Nested group CV on the shared folds, threshold selection and model/weight saving.

For every model x seed x outer fold:

1. tune on the outer-train rows with the shared inner splits
   (``GridSearchCV(..., refit=False)``; subject groups go to GROUP_AWARE models),
2. refit the selected configuration on every inner-train split to obtain inner
   out-of-fold (OOF) probabilities for the whole outer-train set,
3. select both threshold variants from that inner OOF set only, and
4. fit the final pipeline on the full outer-train set in the main process,
   predict the outer test rows and optionally save a joblib bundle.

With ``save_weights`` enabled, :mod:`baseline.export` writes inspectable ``weights/`` files
next to the canonical joblib bundle; a weights export failure is logged but never stops the run.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV

from . import export, metrics, models
from .data import Cohort, Folds

PREDICTION_COLUMNS = [
    "seed", "outer_fold", "threshold_variant", "session_id", "subject_id",
    "y_true", "prob", "threshold", "y_pred", "threshold_feasible",
]
THRESHOLD_COLUMNS = [
    "seed", "outer_fold", "threshold_variant", "rule", "sen_min", "spec_min",
    "threshold", "oof_sen", "oof_spec", "oof_j", "threshold_feasible", "primary",
]
BEST_PARAMS_COLUMNS = ["seed", "outer_fold", "params_json", "val_auc"]
METRIC_COLUMNS = ["seed", "threshold_variant", "auc", "acc", "sen", "spec", "ppv", "npv"]


@dataclass
class FoldResult:
    test_idx: np.ndarray
    prob_test: np.ndarray
    oof_inner: np.ndarray
    best_params: dict[str, Any]
    val_auc: float
    thresholds: dict[str, float]
    feasible: dict[str, bool]
    oof_stats: dict[str, tuple[float, float, float]]
    pipeline: Any


@dataclass
class ModelResult:
    predictions: pd.DataFrame
    thresholds: pd.DataFrame
    best_params: pd.DataFrame
    metrics_per_seed: pd.DataFrame


def _inner_fit_predict(pipeline, X, y, groups, inner_train, inner_test, group_aware):
    """Clone, fit on one inner-train split and return inner-test P(case)."""
    estimator = clone(pipeline)
    kwargs = {"clf__groups": groups[inner_train]} if group_aware else {}
    estimator.fit(X[inner_train], y[inner_train], **kwargs)
    return estimator.predict_proba(X[inner_test])[:, 1]


def run_fold(name: str, mcfg: dict, cohort: Cohort, folds: Folds, k: int, seed: int,
             cfg: dict, smoke: bool = False) -> FoldResult:
    """Run one outer fold: tune, build inner OOF, select thresholds, fit and predict."""
    train_idx, test_idx = folds.outer[k]
    X, y, groups = cohort.X, cohort.y, cohort.groups
    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    group_aware = name in models.GROUP_AWARE
    fit_kwargs = {"clf__groups": groups_train} if group_aware else {}
    inner_splits = folds.inner[k]

    grid = mcfg.get("grid") or {}
    if smoke:
        grid = models.shrink_grid(grid)
    n_jobs = int(mcfg.get("n_jobs", cfg.get("n_jobs", 1)))

    pipeline = models.build(name, seed, dict(mcfg.get("params") or {}))
    best_params: dict[str, Any] = {}
    val_auc = float("nan")
    if grid:
        search = GridSearchCV(pipeline, models.prefix_grid(grid), scoring="roc_auc",
                              cv=inner_splits, refit=False, n_jobs=n_jobs)
        search.fit(X_train, y_train, **fit_kwargs)
        best_params = {key.removeprefix("clf__"): value
                       for key, value in search.best_params_.items()}
        val_auc = float(search.best_score_)
        pipeline.set_params(**{f"clf__{key}": value for key, value in best_params.items()})

    # Inner OOF probabilities from the selected configuration. The final fit below
    # runs in the main process, never in a joblib worker.
    calls = [(pipeline, X_train, y_train, groups_train, tr, te, group_aware)
             for tr, te in inner_splits]
    if n_jobs > 1:
        inner_probs = Parallel(n_jobs=n_jobs)(delayed(_inner_fit_predict)(*c) for c in calls)
    else:
        inner_probs = [_inner_fit_predict(*c) for c in calls]
    oof = np.full(len(train_idx), np.nan)
    for (_, inner_test), prob in zip(inner_splits, inner_probs):
        oof[inner_test] = prob
    assert np.isfinite(oof).all(), f"{name} fold {k}: inner OOF is incomplete"

    if not grid:
        val_auc = float(np.mean([roc_auc_score(y_train[te], prob)
                                 for (_, te), prob in zip(inner_splits, inner_probs)]))

    # Both threshold variants come from the same inner OOF set (never outer test).
    thresholds, feasible, oof_stats = {}, {}, {}
    for variant, spec in cfg["threshold"]["variants"].items():
        if spec["rule"] == "youden":
            thresholds[variant], feasible[variant] = metrics.youden_threshold(y_train, oof), True
        else:
            value, ok = metrics.constrained_youden_threshold(
                y_train, oof, spec["sen_min"], spec["spec_min"])
            thresholds[variant], feasible[variant] = float(value), bool(ok)
        oof_stats[variant] = metrics.threshold_stats(y_train, oof, thresholds[variant])

    pipeline.fit(X_train, y_train, **fit_kwargs)
    prob_test = pipeline.predict_proba(X[test_idx])[:, 1]
    return FoldResult(test_idx, prob_test, oof, best_params, val_auc, thresholds, feasible,
                      oof_stats, pipeline)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def run_model(name: str, mcfg: dict, cohort: Cohort, folds: Folds, seeds: list[int],
              cfg: dict, out_dir: str | Path, smoke: bool = False, log=print) -> ModelResult:
    """Run seeds x outer folds for one model and write its CSVs (plus bundles/weights)."""
    out_dir = Path(out_dir)
    save_models = bool(cfg["save_models"])
    save_weights = bool(cfg.get("save_weights", False))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    weights_dir = out_dir / "weights"
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    if save_weights:
        weights_dir.mkdir(parents=True, exist_ok=True)
    threshold_cfg = cfg["threshold"]
    primary = threshold_cfg["primary"]

    prediction_rows, threshold_rows, best_rows = [], [], []
    for seed in seeds:
        np.random.seed(seed)
        started = time.perf_counter()
        for k in range(folds.n_outer_folds):
            result = run_fold(name, mcfg, cohort, folds, k, seed, cfg, smoke=smoke)
            for variant, spec in threshold_cfg["variants"].items():
                threshold = result.thresholds[variant]
                feasible = result.feasible[variant]
                for index, prob in zip(result.test_idx, result.prob_test):
                    prediction_rows.append({
                        "seed": seed, "outer_fold": k, "threshold_variant": variant,
                        "session_id": cohort.session_ids[index],
                        "subject_id": cohort.subject_ids[index],
                        "y_true": int(cohort.y[index]), "prob": float(prob),
                        "threshold": threshold, "y_pred": int(prob >= threshold),
                        "threshold_feasible": feasible,
                    })
                sen, spc, j = result.oof_stats[variant]
                threshold_rows.append({
                    "seed": seed, "outer_fold": k, "threshold_variant": variant,
                    "rule": spec["rule"], "sen_min": spec.get("sen_min"),
                    "spec_min": spec.get("spec_min"), "threshold": threshold,
                    "oof_sen": float(sen), "oof_spec": float(spc), "oof_j": float(j),
                    "threshold_feasible": feasible, "primary": variant == primary,
                })
            best_rows.append({
                "seed": seed, "outer_fold": k,
                "params_json": json.dumps(result.best_params, sort_keys=True,
                                          default=_json_default),
                "val_auc": float(result.val_auc),
            })
            if not result.feasible.get("constrained", True):
                log(f"[{name}] seed={seed} fold={k}: constrained floors not met; "
                    "fallback Youden")
            if save_models:
                joblib.dump({
                    "model": name, "seed": seed, "outer_fold": k,
                    "pipeline": result.pipeline,
                    "feature_names": list(cohort.feature_names),
                    "thresholds": result.thresholds,
                    "primary_variant": primary,
                    "feasible_constrained": result.feasible.get("constrained", False),
                    "best_params": result.best_params,
                    "val_auc": result.val_auc,
                }, model_dir / f"{name}_seed{seed}_fold{k}.joblib", compress=3)
            if save_weights:
                try:
                    export.export_fold_weights(
                        name, result.pipeline, list(cohort.feature_names), weights_dir,
                        seed=seed, outer_fold=k, best_params=result.best_params,
                        val_auc=result.val_auc)
                except Exception as exc:  # defensive: weights must never stop a run
                    log(f"[{name}] seed={seed} fold={k}: weights export failed "
                        f"({type(exc).__name__}: {exc}); carrying on")
        log(f"[{name}] seed={seed} done in {time.perf_counter() - started:.1f}s")

    def frame(rows, columns, keys):
        return pd.DataFrame(rows, columns=columns).sort_values(
            keys, kind="stable").reset_index(drop=True)

    predictions = frame(prediction_rows, PREDICTION_COLUMNS,
                        ["seed", "outer_fold", "threshold_variant"])
    thresholds = frame(threshold_rows, THRESHOLD_COLUMNS,
                       ["seed", "outer_fold", "threshold_variant"])
    best_params = frame(best_rows, BEST_PARAMS_COLUMNS, ["seed", "outer_fold"])
    per_seed = metrics.per_seed_metrics(
        predictions["y_true"], predictions["prob"], predictions["y_pred"],
        predictions["seed"], predictions["threshold_variant"])
    metrics_per_seed = frame(
        [{"seed": seed, "threshold_variant": variant, **values}
         for (seed, variant), values in per_seed.items()],
        METRIC_COLUMNS, ["seed", "threshold_variant"])

    predictions.to_csv(out_dir / "predictions.csv", index=False)
    thresholds.to_csv(out_dir / "thresholds.csv", index=False)
    best_params.to_csv(out_dir / "best_params.csv", index=False)
    metrics_per_seed.to_csv(out_dir / "metrics_per_seed.csv", index=False)
    return ModelResult(predictions, thresholds, best_params, metrics_per_seed)
