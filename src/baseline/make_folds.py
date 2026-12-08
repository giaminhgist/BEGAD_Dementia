"""Generate, validate and write the shared subject-grouped fold files.

``python -m baseline.make_folds [--config PATH]`` writes ``outer_folds_seed42.csv``,
``inner_folds_seed42.csv`` and ``fold_meta.yaml`` next to the paths in the config. The
generator is :func:`baseline.data.make_folds`; this module only serialises and validates it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import DEFAULT_CONFIG, Cohort, Folds, load_cohort, load_config, load_folds, make_folds

SEED = 42
N_OUTER = 4
N_INNER = 4
OUTER_COLUMNS = ["session_id", "subject_id", "y", "outer_fold"]
INNER_COLUMNS = ["session_id", "subject_id", "y", "outer_fold", "inner_fold"]


def outer_frame(cohort: Cohort, folds: Folds) -> pd.DataFrame:
    """One row per session in cohort order, naming the outer fold that tests it."""
    outer_fold = np.full(len(cohort.y), -1, dtype=int)
    for k, (_, test) in enumerate(folds.outer):
        outer_fold[test] = k
    if (outer_fold < 0).any():
        raise ValueError("outer folds do not cover every session")
    return pd.DataFrame({
        "session_id": cohort.session_ids,
        "subject_id": cohort.subject_ids,
        "y": cohort.y.astype(int),
        "outer_fold": outer_fold,
    }, columns=OUTER_COLUMNS)


def inner_frame(cohort: Cohort, folds: Folds) -> pd.DataFrame:
    """One row per outer-training session and outer fold (3 x 203 rows for 4 folds)."""
    rows = []
    for k, (train, _) in enumerate(folds.outer):
        inner_fold = np.full(len(train), -1, dtype=int)
        for j, (_, test) in enumerate(folds.inner[k]):
            inner_fold[test] = j
        if (inner_fold < 0).any():
            raise ValueError(f"inner folds of outer fold {k} do not cover its training rows")
        for local, position in enumerate(train):
            rows.append({
                "session_id": cohort.session_ids[position],
                "subject_id": cohort.subject_ids[position],
                "y": int(cohort.y[position]),
                "outer_fold": k,
                "inner_fold": int(inner_fold[local]),
            })
    return pd.DataFrame(rows, columns=INNER_COLUMNS)


def validate_folds(folds: Folds, cohort: Cohort) -> None:
    """Raise unless the splits partition the cohort and are subject-disjoint with both classes."""
    n = len(cohort.y)
    if folds.n_outer_folds != N_OUTER:
        raise ValueError(f"expected {N_OUTER} outer folds, found {folds.n_outer_folds}")
    tests = np.sort(np.concatenate([test for _, test in folds.outer]))
    if not np.array_equal(tests, np.arange(n)):
        raise ValueError("outer folds do not partition all sessions exactly once")
    for k, (train, test) in enumerate(folds.outer):
        label = f"outer fold {k}"
        _validate_split(cohort, train, test, label)
        if len(folds.inner[k]) != N_INNER:
            raise ValueError(f"{label}: expected {N_INNER} inner folds, found {len(folds.inner[k])}")
        inner_tests = np.sort(np.concatenate([te for _, te in folds.inner[k]]))
        if not np.array_equal(inner_tests, np.arange(len(train))):
            raise ValueError(f"inner folds of {label} do not partition its training rows")
        y_train, groups_train = cohort.y[train], cohort.groups[train]
        for j, (inner_train, inner_test) in enumerate(folds.inner[k]):
            inner_label = f"inner fold {j} of {label}"
            if set(groups_train[inner_train]) & set(groups_train[inner_test]):
                raise ValueError(f"subject leakage in {inner_label}")
            if set(y_train[inner_train].tolist()) != {0, 1}:
                raise ValueError(f"{inner_label}: train part lacks a class")
            if set(y_train[inner_test].tolist()) != {0, 1}:
                raise ValueError(f"{inner_label}: test part lacks a class")


def _validate_split(cohort: Cohort, train: np.ndarray, test: np.ndarray, label: str) -> None:
    if set(cohort.groups[train]) & set(cohort.groups[test]):
        raise ValueError(f"subject leakage in {label}")
    if set(cohort.y[test].tolist()) != {0, 1}:
        raise ValueError(f"{label}: test part lacks a class")
    if set(cohort.y[train].tolist()) != {0, 1}:
        raise ValueError(f"{label}: train part lacks a class")


def assert_same_folds(left: Folds, right: Folds) -> None:
    """Raise unless two fold sets are numerically identical."""
    pairs = [(left.outer, right.outer, "outer")]
    for k, (a_k, b_k) in enumerate(zip(left.inner, right.inner, strict=True)):
        pairs.append((a_k, b_k, f"inner of outer fold {k}"))
    for a_all, b_all, label in pairs:
        if len(a_all) != len(b_all):
            raise ValueError(f"{label}: fold count differs")
        for fold, ((a_tr, a_te), (b_tr, b_te)) in enumerate(zip(a_all, b_all, strict=True)):
            if not (np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)):
                raise ValueError(f"{label} fold {fold}: loaded folds differ from the generator")


def write_folds(folds: Folds, cohort: Cohort, out_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write the two CSV files and ``fold_meta.yaml`` under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outer_path = out_dir / "outer_folds_seed42.csv"
    inner_path = out_dir / "inner_folds_seed42.csv"
    meta_path = out_dir / "fold_meta.yaml"
    outer, inner = outer_frame(cohort, folds), inner_frame(cohort, folds)
    outer.to_csv(outer_path, index=False)
    inner.to_csv(inner_path, index=False)
    n_pos = int(cohort.y.sum())
    meta = {
        "seed": SEED,
        "n_outer": N_OUTER,
        "n_inner": N_INNER,
        "sessions": int(len(cohort.y)),
        "subjects": int(len(np.unique(cohort.subject_ids))),
        "classes": {"CN": int(len(cohort.y) - n_pos), "case": n_pos},
        "inner_rows": int(len(inner)),
        "generator": (
            "StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42) on session "
            "labels with subject_id groups; inner folds are rebuilt inside every "
            "outer-training set with the same splitter and seed."
        ),
    }
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return outer_path, inner_path, meta_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the shared 4x4 subject-grouped folds.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="config YAML")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cohort = load_cohort(cfg)
    folds = make_folds(cohort.y, cohort.groups, N_OUTER, N_INNER, SEED)
    validate_folds(folds, cohort)
    outer_path, inner_path, meta_path = write_folds(folds, cohort, cfg["folds"]["outer"].parent)
    loaded = load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    assert_same_folds(folds, loaded)

    n_pos = int(cohort.y.sum())
    print(f"Cohort: {len(cohort.y)} sessions, {len(np.unique(cohort.subject_ids))} subjects, "
          f"{len(cohort.y) - n_pos} CN / {n_pos} case")
    print(f"Folds: {folds.n_outer_folds} outer x {len(folds.inner[0])} inner (seed {SEED})")
    print(f"Wrote: {outer_path} ({len(outer_frame(cohort, folds))} rows)")
    print(f"Wrote: {inner_path} ({len(inner_frame(cohort, folds))} rows)")
    print(f"Validated: partition, subject-disjoint splits, both classes, loaded == generator")
    print(f"Meta: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
