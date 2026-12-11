"""GazeProto experiment runner: nested CV over the committed BEGAD folds and the CLI.

Run from the repository root::

    PYTHONPATH=src:src/GazeProto uv run python -m GazeProto.run --config src/GazeProto/config.yaml --smoke

Seeds: ``--seeds`` > ``seeds_file``. ``ARMY_SEED`` is deliberately ignored (as in the baseline);
every fit is seeded from the seed list. ``--smoke`` keeps the first ``smoke.seeds`` seeds and caps the bootstrap draws. The summary and MMSE contrasts are written
only for the full protocol, which also requires the seeds to come from ``seeds_file``.
Every run writes ``run_meta.json`` (seed source and all CLI overrides). Dev flags
(``--outer-folds``,
``--max-epochs``, ``--output-root``) restrict the protocol; a restricted run
writes raw artifacts only (no summary / MMSE contrasts) because those need the full protocol.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from joblib import Parallel, delayed

from baseline import data as bdata
from baseline import metrics as bm
from baseline import run as baseline_run
from baseline.data import REPO_ROOT

from . import evaluation, train

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"

DIAG_COLUMNS = [
    "seed", "outer", "inner", "lr", "weight_decay", "e_star", "stop_epoch",
    "smoothed_best_auc", "val_auc_at_estar", "best_val_ce", "tau", "alpha", "k_eff_mean", "q_eff_mean", "n_episodes_full",
    "n_episodes_fallback", "dropped_episodes", "embedding_collapse_fraction",
    "n_zero_prototypes", "embedding_collapse_fraction_train_total",
    "n_zero_prototypes_train_total", "n_train_subjects", "n_mixed_subjects", "seconds"]
TRACE_COLUMNS = ["seed", "outer", "inner", "lr", "weight_decay", "epoch", "train_loss",
                 "val_auc", "val_ce", "mean_auc", "smoothed_auc", "tau", "alpha",
                 "n_dropped"]


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = bdata.load_config(path)
    cfg["clinical"]["source_path"] = REPO_ROOT / cfg["clinical"]["source_path"]
    return cfg


def resolve_seeds(cfg: dict[str, Any], cli_seeds: Sequence[int] | None,
                  ) -> tuple[list[int], str]:
    """``--seeds`` else ``seeds_file``. ``ARMY_SEED`` is intentionally not read."""
    if cli_seeds:
        return bdata.validate_seeds(list(cli_seeds), "--seeds"), "cli"
    return bdata.load_seeds(cfg), "seeds_file"


def run_seed(seed: int, x: np.ndarray, y: np.ndarray, subject_ids: np.ndarray,
             folds: bdata.Folds, pcfg: dict[str, Any], outer_folds: Sequence[int],
             keep_models: bool,
             log: bool = False) -> list[train.OuterResult]:
    train.set_determinism(seed)
    results = []
    for outer in outer_folds:
        started = time.perf_counter()
        train_idx, test_idx = folds.outer[outer]
        result = train.run_outer_fold(
            x, y, subject_ids, train_idx, test_idx, folds.inner[outer], pcfg, seed, outer,
            keep_models)
        seconds = time.perf_counter() - started
        n_fits = len(result.diag_rows)
        results.append(result)
        if log:
            print(f"seed {seed} outer {outer}: e* {result.e_star} stop {result.stop_epoch} "
                  f"smoothed_auc {result.smoothed_best_auc:.4f} {seconds:.1f}s "
                  f"({seconds / n_fits:.2f}s/fit)", flush=True)
    return results


def _save_models(results: Sequence[train.OuterResult], root: Path) -> None:
    for result in results:
        folder = root / f"seed_{result.seed}" / f"outer_{result.outer}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, payload in result.models.items():
            torch.save(payload, folder / f"{name}.pt")


def run_experiment(config_path: Path, exp_name: str | None = None, smoke: bool = False,
                   cli_seeds: Sequence[int] | None = None,
                   outer_folds: Sequence[int] | None = None,
                   max_epochs: int | None = None, output_root: Path | None = None) -> Path:
    cfg = load_config(config_path)
    pcfg = copy.deepcopy(cfg["gazeproto"])
    if max_epochs is not None:
        pcfg["training"]["max_epochs"] = int(max_epochs)
    exp_name = baseline_run.experiment_name(exp_name)
    seeds, seed_source = resolve_seeds(cfg, cli_seeds)
    n_boot = int(cfg["bootstrap"]["n"])
    if smoke:
        seeds = seeds[:int(cfg["smoke"]["seeds"])]
        n_boot = min(n_boot, int(cfg["smoke"]["bootstrap_n"]))

    cohort = bdata.load_cohort(cfg)
    folds = bdata.load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    n_outer = folds.n_outer_folds
    outer_list = list(range(n_outer)) if outer_folds is None else [int(o) for o in outer_folds]
    full = (seed_source == "seeds_file" and outer_list == list(range(n_outer))
            and max_epochs is None)
    draws = bm.draws_from_predictions(cohort.subject_ids, cohort.y, n_boot,
                                      cfg["bootstrap"]["seed"])

    exp_dir = Path(output_root or cfg["output_root"]) / exp_name
    if exp_dir.exists():
        raise FileExistsError(f"experiment directory already exists: {exp_dir}")
    exp_dir.mkdir(parents=True)
    baseline_run._write_effective_seeds(seeds, exp_dir / "seeds.yaml")
    baseline_run._write_config_copy(config_path, exp_dir / "seeds.yaml", exp_dir / "config.yaml")
    bm.save_bootstrap_draws(draws, exp_dir / "bootstrap_draws.npz")
    run_meta = {
        "seed_source": seed_source, "seeds": [int(s) for s in seeds], "smoke": bool(smoke),
        "full_protocol": bool(full), "n_bootstrap": n_boot,
        "overrides": {
            "config": str(config_path), "exp_name": exp_name,
            "cli_seeds": None if cli_seeds is None else [int(s) for s in cli_seeds],
            "outer_folds": None if outer_folds is None else [int(o) for o in outer_folds],
            "max_epochs": max_epochs,
            "output_root": None if output_root is None else str(output_root)}}
    (exp_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    model_name = pcfg["model_name"]
    n_pos = int(cohort.y.sum())
    print(f"Cohort: {len(cohort.y)} sessions, {len(set(cohort.subject_ids.tolist()))} subjects, "
          f"{len(cohort.y) - n_pos} CN / {n_pos} case")
    print(f"Seeds ({seed_source}): {len(seeds)} {seeds}; outer folds {outer_list}; "
          f"smoke={smoke} full_protocol={full}; bootstrap n={n_boot}")

    n_jobs = int(cfg.get("n_jobs", 1))
    keep = bool(cfg.get("save_models", False))
    args = (cohort.X, cohort.y, cohort.subject_ids, folds, pcfg, outer_list, keep)
    if n_jobs > 1 and len(seeds) > 1:
        per_seed = Parallel(n_jobs=n_jobs)(delayed(run_seed)(s, *args) for s in seeds)
    else:
        per_seed = [run_seed(s, *args, log=True) for s in seeds]
    results = [r for seed_results in per_seed for r in seed_results]

    name = model_name
    rows: dict[str, list] = {"predictions": [], "thresholds": [], "best_params": [],
                             "selection": []}
    for result in results:
        for key, items in evaluation.result_rows(
                result, cohort.y, cohort.session_ids, cohort.subject_ids,
                cfg["threshold"]).items():
            rows[key].extend(items)
    frames = evaluation.frames_from_rows(rows)
    model_dir = exp_dir / name
    (model_dir / "selection").mkdir(parents=True)
    frames["predictions"].to_csv(model_dir / "predictions.csv", index=False)
    frames["thresholds"].to_csv(model_dir / "thresholds.csv", index=False)
    frames["best_params"].to_csv(model_dir / "best_params.csv", index=False)
    frames["selection"].to_csv(model_dir / "selection" / "oof.csv", index=False)
    metrics = evaluation.metrics_per_seed(frames["predictions"])
    metrics.to_csv(model_dir / "metrics_per_seed.csv", index=False)

    diag = pd.DataFrame([row for r in results for row in r.diag_rows], columns=DIAG_COLUMNS)
    diag.sort_values(["seed", "outer", "inner"], kind="stable").to_csv(
        exp_dir / "proto_diagnostics.csv", index=False)
    trace = pd.DataFrame([row for r in results for row in r.trace_rows],
                         columns=TRACE_COLUMNS)
    trace.to_csv(exp_dir / "epoch_trace.csv", index=False)
    if keep:
        _save_models(results, exp_dir / "models")

    if full:
        mmse = evaluation.mmse_predictions(cfg, cohort.session_ids, cohort.subject_ids,
                                           cohort.y)
        summary = baseline_run.compute_summary(
            name, frames["predictions"], frames["best_params"], draws, cfg["threshold"])
        summary["n_seeds"] = len(seeds)
        summary.to_csv(exp_dir / name / "summary.csv", index=False)
        summary.to_csv(exp_dir / "summary_all.csv", index=False)
        evaluation.mmse_contrast_table(frames["predictions"], mmse, draws, name).to_csv(
            exp_dir / "mmse_contrasts.csv", index=False)
    else:
        print("restricted run: summary_all / mmse_contrasts not written")
    print(f"Experiment: {exp_dir}")
    return exp_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GazeProto nested CV (BEGAD CN vs MCI+AD).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true",
                        help="first smoke.seeds seeds and capped bootstrap draws")
    parser.add_argument("--seeds", nargs="+", type=int, help="override the seed list")
    parser.add_argument("--exp-name", help="experiment directory name (default: date)")
    parser.add_argument("--output-root", type=Path, help="override output_root (dev)")
    parser.add_argument("--outer-folds", nargs="+", type=int, help="dev: subset of outer folds")
    parser.add_argument("--max-epochs", type=int, help="dev: cap epochs")
    a = parser.parse_args(argv)
    run_experiment(a.config, a.exp_name, a.smoke, a.seeds, a.outer_folds,
                   a.max_epochs, a.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
