"""Clinical Baseline: a fixed external rule, impaired (1) if MMSE <= 28, else 0.

No fitting and no CV. The cut-off comes from Atiya et al., Alzheimer's & Dementia: DADM
2026, doi:10.1002/dad2.70291 (ADNI, CN vs MCI). The score is the binary 0/1 prediction, so
AUC = (sen + spec) / 2. Only sessions of the baseline cohort with a non-missing MMSE are
evaluated; nothing is imputed.

Confidence intervals reuse the experiment's stored subject-cluster draws
(``bootstrap_draws.npz``). Sessions without MMSE are dropped, so subjects with no evaluated
session are removed from the draws: their count columns are deleted (``restrict_draws``),
and every other subject keeps its stored per-draw counts. A subject with only some sessions
evaluated keeps its draw count for those sessions. Draws are therefore the same resampling
as for the other models, restricted to the evaluated rows. Undefined draws (one outcome
class absent, or no predicted positive/negative for PPV/NPV) are handled by
``baseline.metrics.bootstrap_seed_mean_ci`` and dropped exactly as for the other metrics.
"""
from __future__ import annotations

import argparse
import operator
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import cv, metrics
from .data import DEFAULT_CONFIG, REPO_ROOT
from .resummarize import load_draws
from .run import FOLDMEAN_METHOD, SUMMARY_COLUMNS, _foldmean_auc

RULES = {"<=": operator.le, "<": operator.lt}
SEED = 0  # single pseudo-seed
THRESHOLD = 0.5


def load_clinical_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {"data_path": REPO_ROOT / cfg["data_path"],
            "outer": REPO_ROOT / cfg["folds"]["outer"],
            "positive_codes": cfg["cohort"]["positive_codes"],
            **cfg["clinical_baseline"]}


def clinical_predict(mmse, cutoff: float, rule: str = "<=") -> np.ndarray:
    """1 where ``mmse <rule> cutoff``; NaN MMSE must be removed by the caller."""
    return RULES[rule](np.asarray(mmse, dtype=float), cutoff).astype(int)


def build_predictions(cohort: pd.DataFrame, participants: pd.DataFrame, folds: pd.DataFrame,
                      cfg: dict) -> pd.DataFrame:
    """Baseline-schema predictions for the cohort sessions with a non-missing MMSE."""
    pos = list(cfg["positive_codes"])
    base = cohort[["session_id", "subject_id", "group_code"]].copy()
    base["y_true"] = base["group_code"].isin(pos).astype(int)
    mmse = participants[["session_id", cfg["mmse_col"]]].drop_duplicates("session_id")
    base = base.merge(mmse, on="session_id", how="left")
    base = base[base[cfg["mmse_col"]].notna()]
    base = base.merge(folds[["session_id", "outer_fold"]], on="session_id", how="left")
    if base["outer_fold"].isna().any():
        raise ValueError("sessions without an outer_fold")
    y_pred = clinical_predict(base[cfg["mmse_col"]], cfg["cutoff"], cfg["rule"])
    out = pd.DataFrame({
        "seed": SEED, "outer_fold": base["outer_fold"].astype(int).to_numpy(),
        "threshold_variant": cfg["threshold_variant"],
        "session_id": base["session_id"].to_numpy(),
        "subject_id": base["subject_id"].to_numpy(),
        "y_true": base["y_true"].to_numpy(),
        "prob": y_pred.astype(float), "threshold": THRESHOLD, "y_pred": y_pred,
        "threshold_feasible": True})
    return out[cv.PREDICTION_COLUMNS].reset_index(drop=True)


def restrict_draws(draws: metrics.Draws, subject_ids) -> metrics.Draws:
    """Keep only the draw columns of subjects present among the evaluated sessions."""
    keep_set = set(np.asarray(subject_ids).astype(str).tolist())
    stored = np.asarray(draws["subjects"]).astype(str)
    missing = keep_set - set(stored.tolist())
    if missing:
        raise ValueError(f"subjects absent from stored draws: {sorted(missing)[:3]}")
    keep = np.array([s in keep_set for s in stored.tolist()])
    return {"subjects": stored[keep], "ever_mci": np.asarray(draws["ever_mci"])[keep],
            "counts": np.asarray(draws["counts"])[:, keep], "rng_seed": draws["rng_seed"]}


def compute_summary(predictions: pd.DataFrame, draws: metrics.Draws, model: str,
                    variant: str) -> pd.DataFrame:
    """Summary rows with the other models' columns; no val_auc row (nothing is tuned)."""
    draws = restrict_draws(draws, predictions["subject_id"])
    base = {"model": model, "threshold_variant": variant, "primary": True}
    rows = []

    def add(name):
        ci = metrics.bootstrap_seed_mean_ci(
            predictions["y_true"], predictions["prob"], predictions["y_pred"],
            predictions["seed"], predictions["subject_id"], draws, metric=name)
        rows.append({**base, "metric": f"test_{name}", "mean": ci["mean"],
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     "ci_method": metrics.BOOT_METHOD})

    for name in metrics.METRICS:
        add(name)
    rows.append({**base, "metric": "test_auc_foldmean", "mean": _foldmean_auc(predictions),
                 "ci_method": FOLDMEAN_METHOD})
    for name in metrics.PREDICTIVE_VALUES:
        add(name)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def run(experiment: Path, config: Path = DEFAULT_CONFIG) -> pd.DataFrame:
    experiment = Path(experiment)
    cfg = load_clinical_config(config)
    cohort = pd.read_csv(cfg["data_path"], usecols=["session_id", "subject_id", "group_code"])
    cohort = cohort[cohort["group_code"].isin([0, 1, 2])]
    participants = pd.read_csv(REPO_ROOT / cfg["source_path"])
    folds = pd.read_csv(cfg["outer"])
    predictions = build_predictions(cohort, participants, folds, cfg)
    draws = load_draws(experiment / "bootstrap_draws.npz")
    summary = compute_summary(predictions, draws, cfg["name"], cfg["threshold_variant"])
    per_seed = pd.DataFrame(
        [{"seed": s, "threshold_variant": v, **m} for (s, v), m in metrics.per_seed_metrics(
            predictions["y_true"], predictions["prob"], predictions["y_pred"],
            predictions["seed"], predictions["threshold_variant"]).items()],
        columns=cv.METRIC_COLUMNS)
    out = experiment / cfg["out_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    n_pos = int(predictions["y_true"].sum())
    print(f"clinical_baseline: {len(predictions)} sessions ({len(predictions) - n_pos} CN, "
          f"{n_pos} case) -> {out}")
    print(summary[["metric", "mean", "ci_low", "ci_high"]].to_string(index=False))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clinical Baseline (MMSE <= 28).")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    run(args.experiment, args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
