"""Rebuild metrics_per_seed.csv, summary.csv and summary_all.csv of a finished experiment.

No model is fitted: everything is recomputed from the saved ``predictions.csv``,
``best_params.csv`` and ``bootstrap_draws.npz`` through the same code paths as
:mod:`baseline.run` / :mod:`baseline.cv`.

``python -m baseline.resummarize --experiment output/baseline/<experiment>``
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import cv, metrics
from .run import compute_summary


def load_draws(path: Path) -> metrics.Draws:
    with np.load(path) as data:
        return {"subjects": data["subjects"], "ever_mci": data["ever_mci"],
                "counts": data["counts"], "rng_seed": int(data["rng_seed"])}


def metrics_per_seed_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    """Same construction as :func:`baseline.cv.run_model`."""
    per_seed = metrics.per_seed_metrics(
        predictions["y_true"], predictions["prob"], predictions["y_pred"],
        predictions["seed"], predictions["threshold_variant"])
    rows = [{"seed": seed, "threshold_variant": variant, **values}
            for (seed, variant), values in per_seed.items()]
    return pd.DataFrame(rows, columns=cv.METRIC_COLUMNS).sort_values(
        ["seed", "threshold_variant"], kind="stable").reset_index(drop=True)


def resummarize(experiment: Path) -> pd.DataFrame:
    experiment = Path(experiment)
    cfg = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))
    draws = load_draws(experiment / "bootstrap_draws.npz")
    candidates = sorted(d for d in experiment.iterdir()
                        if d.is_dir() and (d / "predictions.csv").exists())
    # Fitted models have best_params.csv; fixed rules (e.g. clinical_baseline) do not and
    # are summarised by their own CLI, never mixed into summary_all.csv.
    model_dirs = [d for d in candidates if (d / "best_params.csv").exists()]
    for d in candidates:
        if d not in model_dirs:
            print(f"{d.name}: skipped (no best_params.csv; not a fitted model)", flush=True)
    # Keep the summary_all model order when present, else config order, else alphabetical.
    order = [m for m in cfg["models"] if m in {d.name for d in model_dirs}]
    order += sorted({d.name for d in model_dirs} - set(order))
    summaries = []
    for model in order:
        model_dir = experiment / model
        predictions = pd.read_csv(model_dir / "predictions.csv")
        best_params = pd.read_csv(model_dir / "best_params.csv")
        metrics_per_seed_frame(predictions).to_csv(model_dir / "metrics_per_seed.csv",
                                                   index=False)
        summary = compute_summary(model, predictions, best_params, draws, cfg["threshold"])
        summary.to_csv(model_dir / "summary.csv", index=False)
        summaries.append(summary)
        print(f"{model}: rewrote metrics_per_seed.csv and summary.csv", flush=True)
    summary_all = pd.concat(summaries, ignore_index=True)
    summary_all.to_csv(experiment / "summary_all.csv", index=False)
    print(f"Summary: {experiment / 'summary_all.csv'} ({len(summary_all)} rows)")
    return summary_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute baseline summaries without fitting.")
    parser.add_argument("--experiment", type=Path, required=True, help="experiment directory")
    resummarize(parser.parse_args(argv).experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
