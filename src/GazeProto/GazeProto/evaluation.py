"""Thresholds from inner OOF, prediction/threshold rows and the MMSE paired contrast.

Thresholds are chosen on the inner out-of-fold probabilities (each fold at the shared e*) only;
the outer-test labels are attached to the rows after scoring. The MMSE contrast is the
head AUC minus the MMSE AUC inside each subject-cluster draw, seed mean first.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baseline import clinical
from baseline import cv as baseline_cv
from baseline import metrics as bm
from baseline.metrics import CI_PERCENTILES, Draws

from .train import OuterResult

MMSE_SUBSET = "mmse_le_28"
MMSE_CONTRAST_COLUMNS = [
    "head", "threshold_variant", "subset", "n_seeds", "n_sessions", "n_subjects",
    "auc_head", "auc_mmse", "delta", "ci_low", "ci_high", "n_draws", "n_undefined_draws",
]


def thresholds_from_oof(y_true, oof, threshold_cfg: Mapping[str, Any]):
    thresholds, feasible, stats = {}, {}, {}
    for rule_name, spec in threshold_cfg["variants"].items():
        if spec["rule"] == "youden":
            value, ok = bm.youden_threshold(y_true, oof), True
        else:
            value, ok = bm.constrained_youden_threshold(
                y_true, oof, float(spec["sen_min"]), float(spec["spec_min"]))
        thresholds[rule_name], feasible[rule_name] = float(value), bool(ok)
        stats[rule_name] = bm.threshold_stats(y_true, oof, float(value))
    return thresholds, feasible, stats


def result_rows(result: OuterResult, y: np.ndarray, session_ids, subject_ids,
                threshold_cfg: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Prediction, threshold, best-params and selection rows of one (seed, outer fold).

    The outer-test probabilities are the inner-ensemble mean; thresholds come from the inner
    OOF. This is the first place the outer-test labels ``y[test_idx]`` are read.
    """
    prob_test = result.prob_ensemble
    y_train = np.asarray(y)[result.train_idx]
    thresholds, feasible, stats = thresholds_from_oof(y_train, result.oof, threshold_cfg)
    rows = {"predictions": [], "thresholds": [], "best_params": [], "selection": []}
    primary = threshold_cfg["primary"]
    for rule_name, spec in threshold_cfg["variants"].items():
        thr = thresholds[rule_name]
        for pos, prob in zip(result.test_idx, prob_test):
            rows["predictions"].append({
                "seed": result.seed, "outer_fold": result.outer,
                "threshold_variant": rule_name, "session_id": session_ids[pos],
                "subject_id": subject_ids[pos], "y_true": int(y[pos]), "prob": float(prob),
                "threshold": thr, "y_pred": int(prob >= thr),
                "threshold_feasible": feasible[rule_name]})
        sen, spe, j = stats[rule_name]
        rows["thresholds"].append({
            "seed": result.seed, "outer_fold": result.outer, "threshold_variant": rule_name,
            "rule": spec["rule"], "sen_min": spec.get("sen_min"),
            "spec_min": spec.get("spec_min"), "threshold": thr, "oof_sen": float(sen),
            "oof_spec": float(spe), "oof_j": float(j),
            "threshold_feasible": feasible[rule_name], "primary": rule_name == primary})
    selected_auc = result.smoothed_best_auc
    rows["best_params"].append({
        "seed": result.seed, "outer_fold": result.outer,
        "params_json": json.dumps({
            "lr": result.lr, "weight_decay": result.weight_decay, "e_star": result.e_star,
            "stop_epoch": result.stop_epoch, "fold_aucs_at_estar": result.fold_aucs,
            "smoothed_best_auc": result.smoothed_best_auc},
            sort_keys=True),
        "val_auc": float(selected_auc)})
    for pos, prob in zip(result.train_idx, result.oof):
        rows["selection"].append({
            "seed": result.seed, "outer_fold": result.outer,
            "session_id": session_ids[pos], "prob": float(prob), "y": int(y[pos])})
    return rows


def frames_from_rows(rows: Mapping[str, list[dict[str, Any]]]) -> dict[str, pd.DataFrame]:
    spec = {
        "predictions": (baseline_cv.PREDICTION_COLUMNS, ["seed", "outer_fold", "threshold_variant"]),
        "thresholds": (baseline_cv.THRESHOLD_COLUMNS, ["seed", "outer_fold", "threshold_variant"]),
        "best_params": (baseline_cv.BEST_PARAMS_COLUMNS, ["seed", "outer_fold"]),
        "selection": (["seed", "outer_fold", "session_id", "prob", "y"],
                      ["seed", "outer_fold", "session_id"]),
    }
    return {name: pd.DataFrame(rows[name], columns=cols).sort_values(
        keys, kind="stable").reset_index(drop=True) for name, (cols, keys) in spec.items()}


def metrics_per_seed(predictions: pd.DataFrame) -> pd.DataFrame:
    per_seed = bm.per_seed_metrics(
        predictions["y_true"], predictions["prob"], predictions["y_pred"],
        predictions["seed"], predictions["threshold_variant"])
    frame = pd.DataFrame([{"seed": s, "threshold_variant": v, **m}
                          for (s, v), m in per_seed.items()],
                         columns=baseline_cv.METRIC_COLUMNS)
    return frame.sort_values(["seed", "threshold_variant"], kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------------------ MMSE
def mmse_predictions(cfg: Mapping[str, Any], session_ids, subject_ids, y) -> pd.DataFrame:
    """Sessions with a non-missing MMSE; impaired (1) if MMSE <= cutoff."""
    c = cfg["clinical"]
    table = pd.read_csv(c["source_path"])[["session_id", c["mmse_col"]]]
    table = table.drop_duplicates("session_id").rename(columns={c["mmse_col"]: "mmse"})
    base = pd.DataFrame({"session_id": np.asarray(session_ids).astype(str),
                         "subject_id": np.asarray(subject_ids).astype(str),
                         "y_true": np.asarray(y).astype(int)}).merge(
        table, on="session_id", how="inner")
    base = base[base["mmse"].notna()].reset_index(drop=True)
    base["prob"] = clinical.clinical_predict(base["mmse"], float(c["cutoff"]),
                                             str(c["rule"])).astype(float)
    return base


def _session_weights(draws: Draws, subject_ids) -> np.ndarray:
    subjects = np.asarray(draws["subjects"]).astype(str).tolist()
    position = {s: i for i, s in enumerate(subjects)}
    rows = np.array([position[s] for s in np.asarray(subject_ids).astype(str).tolist()])
    return np.asarray(draws["counts"])[:, rows].astype(float)


def _draw_auc(y, prob, weights) -> np.ndarray:
    y = np.asarray(y).astype(int)
    pos = y == 1
    if not pos.any() or pos.all():
        return np.full(weights.shape[0], np.nan)
    w_pos, w_neg = weights[:, pos], weights[:, ~pos]
    p_pos, p_neg = np.asarray(prob, float)[pos][:, None], np.asarray(prob, float)[~pos][None, :]
    pair = (p_pos > p_neg) + 0.5 * (p_pos == p_neg)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = ((w_pos @ pair) * w_neg).sum(axis=1) / (w_pos.sum(axis=1) * w_neg.sum(axis=1))
    return np.where((w_pos.sum(axis=1) > 0) & (w_neg.sum(axis=1) > 0), values, np.nan)


def _mean_auc(y, prob) -> float:
    return float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float("nan")


def mmse_contrast(predictions: pd.DataFrame, mmse: pd.DataFrame, draws: Draws,
                  head: str, threshold_variant: str,
                  n_seeds: int | None = None) -> dict[str, Any]:
    """Head AUC minus MMSE AUC per bootstrap draw (seed mean first); fails closed on
    any seed that does not cover exactly the MMSE session set, or (``n_seeds`` given,
    default: seeds in ``predictions``) when the MMSE subset sees a different seed count."""
    subset = set(mmse["session_id"].astype(str))
    head_rows = predictions[predictions["threshold_variant"] == threshold_variant]
    head_rows = head_rows[head_rows["session_id"].astype(str).isin(subset)]
    seeds = sorted(head_rows["seed"].unique().tolist())
    if not seeds:
        raise ValueError(f"no {head} predictions on the MMSE subset")
    if n_seeds is None:
        n_seeds = int(predictions["seed"].nunique())
    if len(seeds) != n_seeds:
        raise ValueError(f"expected {n_seeds} seeds on the MMSE subset, found {len(seeds)}")
    restricted = clinical.restrict_draws(draws, mmse["subject_id"])
    per_seed, observed = [], []
    for _, group in head_rows.groupby("seed", sort=True):
        group = group.reset_index(drop=True)
        if len(group) != len(mmse) or set(group["session_id"].astype(str)) != subset:
            raise ValueError("a seed does not cover exactly the MMSE session set")
        per_seed.append(_draw_auc(group["y_true"], group["prob"],
                                  _session_weights(restricted, group["subject_id"])))
        observed.append(_mean_auc(group["y_true"], group["prob"]))
    delta = np.mean(np.vstack(per_seed), axis=0) - _draw_auc(
        mmse["y_true"], mmse["prob"], _session_weights(restricted, mmse["subject_id"]))
    valid = np.isfinite(delta)
    low, high = np.percentile(delta[valid], CI_PERCENTILES) if valid.any() \
        else (float("nan"),) * 2
    auc_head = float(np.nanmean(observed))
    auc_mmse = _mean_auc(mmse["y_true"], mmse["prob"])
    return {"head": head, "threshold_variant": threshold_variant, "subset": MMSE_SUBSET,
            "n_seeds": len(seeds), "n_sessions": len(mmse),
            "n_subjects": int(mmse["subject_id"].nunique()), "auc_head": auc_head,
            "auc_mmse": auc_mmse, "delta": auc_head - auc_mmse, "ci_low": float(low),
            "ci_high": float(high), "n_draws": int(valid.sum()),
            "n_undefined_draws": int(len(delta) - valid.sum())}


def mmse_contrast_table(predictions: pd.DataFrame, mmse: pd.DataFrame, draws: Draws,
                        head: str) -> pd.DataFrame:
    n_seeds = int(predictions["seed"].nunique())
    rows = [mmse_contrast(predictions, mmse, draws, head, str(v), n_seeds)
            for v in sorted(predictions["threshold_variant"].unique().tolist())]
    return pd.DataFrame(rows, columns=MMSE_CONTRAST_COLUMNS)
