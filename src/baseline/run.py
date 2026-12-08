"""Experiment runner: nested CV across models and bootstrap summaries.

Writes one experiment directory under ``output_root``: a copy of the config, the effective
seed list (``seeds.yaml``), ``bootstrap_draws.npz`` (subject-cluster draws shared by every
model), one directory per model (four CSVs from :mod:`baseline.cv`, ``summary.csv``,
``models/*.joblib`` and ``weights/*``) and ``summary_all.csv``.

``python -m baseline.run [--config src/baseline/config.yaml] [--smoke] [--models lr svm]``
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import cv, metrics
from .data import (DEFAULT_CONFIG, load_cohort, load_config, load_folds, load_seeds,
                   validate_seeds, REPO_ROOT)

SUMMARY_COLUMNS = [
    "model", "threshold_variant", "metric", "mean", "ci_low", "ci_high", "ci_method",
    "n_val_values", "val_auc_sd", "primary",
]
FOLDMEAN_METHOD = "descriptive_no_ci"
T_LEVEL = 0.95


EXP_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")


def experiment_name(explicit: str | None = None, now: datetime | None = None) -> str:
    """Explicit name or ``experiment_<DD_MM_YYYY>``."""
    if explicit is not None:
        if not EXP_NAME_RE.fullmatch(explicit) or explicit in {".", ".."}:
            raise ValueError(
                f"invalid experiment name {explicit!r} (exp_name): use only [A-Za-z0-9._-]")
        return explicit
    return (now or datetime.now()).strftime("experiment_%d_%m_%Y")


def resolve_seeds(cfg: dict, cli_seeds: list[int] | None = None) -> list[int]:
    """CLI seeds override the shared seeds file; otherwise read and validate the file."""
    if cli_seeds is not None:
        return validate_seeds(cli_seeds, "--seeds")
    return load_seeds(cfg)


def _foldmean_auc(predictions: pd.DataFrame) -> float:
    """Mean over seeds of the mean within-outer-fold AUC (descriptive)."""
    seed_means = []
    for _, rows in predictions.groupby("seed", sort=True):
        fold_aucs = [roc_auc_score(g["y_true"], g["prob"]) if g["y_true"].nunique() == 2
                     else np.nan for _, g in rows.groupby("outer_fold", sort=True)]
        finite = [value for value in fold_aucs if np.isfinite(value)]
        seed_means.append(float(np.mean(finite)) if finite else np.nan)
    finite = [value for value in seed_means if np.isfinite(value)]
    return float(np.mean(finite)) if finite else np.nan


def _val_auc_stats(best_params: pd.DataFrame) -> tuple[float, float, float, float, int]:
    """Mean, nominal t-interval and SD of the finite seed x fold ``val_auc`` values."""
    values = best_params["val_auc"].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    mean = float(values.mean())
    if n < 2:
        return mean, np.nan, np.nan, np.nan, 1
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.5 + T_LEVEL / 2, n - 1) * sd / np.sqrt(n))
    return mean, mean - half, mean + half, sd, n


def compute_summary(model: str, predictions: pd.DataFrame, best_params: pd.DataFrame,
                    draws: metrics.Draws, threshold_cfg: dict) -> pd.DataFrame:
    """The 16-row ``summary.csv``: bootstrap test metrics, fold-mean AUC, val AUC, PPV/NPV.

    AUC is threshold-independent, so ``test_auc_foldmean`` and ``val_auc`` repeat under
    both variants for a uniform schema.
    """
    primary = threshold_cfg["primary"]
    val_mean, val_low, val_high, val_sd, n_values = _val_auc_stats(best_params)
    rows = []
    for variant in threshold_cfg["variants"]:
        part = predictions[predictions["threshold_variant"] == variant]
        base = {"model": model, "threshold_variant": variant, "primary": variant == primary}
        for name in metrics.METRICS:
            ci = metrics.bootstrap_seed_mean_ci(
                part["y_true"], part["prob"], part["y_pred"], part["seed"],
                part["subject_id"], draws, metric=name)
            rows.append({**base, "metric": f"test_{name}", "mean": ci["mean"],
                         "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "ci_method": metrics.BOOT_METHOD})
        rows.append({**base, "metric": "test_auc_foldmean", "mean": _foldmean_auc(part),
                     "ci_method": FOLDMEAN_METHOD})
        rows.append({**base, "metric": "val_auc", "mean": val_mean, "ci_low": val_low,
                     "ci_high": val_high, "ci_method": metrics.VAL_METHOD,
                     "n_val_values": n_values, "val_auc_sd": val_sd})
    # PPV/NPV rows are appended after the original rows so existing rows keep their position.
    for variant in threshold_cfg["variants"]:
        part = predictions[predictions["threshold_variant"] == variant]
        base = {"model": model, "threshold_variant": variant, "primary": variant == primary}
        for name in metrics.PREDICTIVE_VALUES:
            ci = metrics.bootstrap_seed_mean_ci(
                part["y_true"], part["prob"], part["y_pred"], part["seed"],
                part["subject_id"], draws, metric=name)
            rows.append({**base, "metric": f"test_{name}", "mean": ci["mean"],
                         "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "ci_method": metrics.BOOT_METHOD})
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _write_effective_seeds(seeds: list[int], path: Path) -> None:
    """Record the seeds actually run, not only the source file (smoke/CLI may differ)."""
    path.write_text(yaml.safe_dump({"seeds": [int(seed) for seed in seeds]}, sort_keys=False),
                    encoding="utf-8")


def _write_config_copy(config: Path, seeds_path: Path, dest: Path) -> None:
    """Copy the config, pointing ``seeds_file`` at the experiment's own ``seeds.yaml``.

    Only that line is rewritten, so comments and layout are kept. The path is
    repo-relative when possible, else absolute (``load_config`` accepts both).
    """
    try:
        target = seeds_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        target = seeds_path.resolve().as_posix()
    text = Path(config).read_text(encoding="utf-8")
    line = f"seeds_file: {json.dumps(target)}"  # JSON string is valid quoted YAML
    text, n = re.subn(r"(?m)^seeds_file:.*$", lambda _m: line, text)
    if n != 1:
        raise ValueError(f"{config}: expected exactly one top-level 'seeds_file' line")
    dest.write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    exp_name = experiment_name(args.exp_name)  # validate before touching the filesystem
    cfg = load_config(args.config)
    seeds = resolve_seeds(cfg, args.seeds)
    n_boot = int(cfg["bootstrap"]["n"])
    if args.smoke:
        seeds = seeds[:cfg["smoke"]["seeds"]]
        n_boot = min(n_boot, cfg["smoke"]["bootstrap_n"])
    unknown = set(args.models or []) - set(cfg["models"])
    if unknown:
        raise SystemExit(f"unknown model(s): {sorted(unknown)}")
    selected = [name for name, block in cfg["models"].items()
                if (name in args.models if args.models else block["enabled"])]

    cohort = load_cohort(cfg)
    folds = load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    draws = metrics.draws_from_predictions(
        cohort.subject_ids, cohort.y, n_boot, cfg["bootstrap"]["seed"])

    exp_dir = cfg["output_root"] / exp_name
    if exp_dir.exists():
        raise FileExistsError(f"experiment directory already exists: {exp_dir}")
    exp_dir.mkdir(parents=True)
    _write_effective_seeds(seeds, exp_dir / "seeds.yaml")
    _write_config_copy(args.config, exp_dir / "seeds.yaml", exp_dir / "config.yaml")
    metrics.save_bootstrap_draws(draws, exp_dir / "bootstrap_draws.npz")

    n_pos = int(cohort.y.sum())
    print(f"Cohort: {len(cohort.y)} sessions, {len(np.unique(cohort.subject_ids))} subjects, "
          f"{len(cohort.y) - n_pos} CN / {n_pos} case")
    print(f"Folds: outer={folds.n_outer_folds} inner={len(folds.inner[0])}")
    print(f"Seeds: {len(seeds)} {seeds}")
    print(f"Bootstrap: n={n_boot} seed={cfg['bootstrap']['seed']}")
    print(f"Experiment: {exp_dir}")
    print(f"Models: {selected} smoke={args.smoke}")

    summaries = []
    for model in selected:
        started = time.perf_counter()
        print(f"== {model}: running", flush=True)
        result = cv.run_model(model, cfg["models"][model], cohort, folds, seeds, cfg,
                              exp_dir / model, smoke=args.smoke,
                              log=lambda message: print(message, flush=True))
        summary = compute_summary(model, result.predictions, result.best_params, draws,
                                  cfg["threshold"])
        summary.to_csv(exp_dir / model / "summary.csv", index=False)
        summaries.append(summary)
        print(f"== {model}: finished in {time.perf_counter() - started:.1f}s", flush=True)

    pd.concat(summaries, ignore_index=True).to_csv(exp_dir / "summary_all.csv", index=False)
    print(f"Summary: {exp_dir / 'summary_all.csv'}")
    return exp_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the BEGAD CN vs (MCI+AD) baseline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="config YAML")
    parser.add_argument("--models", nargs="+", help="subset of configured models to run")
    parser.add_argument("--seeds", nargs="+", type=int, help="override the shared seed list")
    parser.add_argument("--smoke", action="store_true",
                        help="first N seeds, first grid value and capped bootstrap draws")
    parser.add_argument("--exp-name", help="experiment directory name (default: date)")
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
