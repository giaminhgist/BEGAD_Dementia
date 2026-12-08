"""Tests for fold generation, serialisation, metadata and invariant validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from baseline.data import Folds, load_cohort, load_config, make_folds
from baseline.make_folds import (INNER_COLUMNS, OUTER_COLUMNS, SEED, assert_same_folds,
                                 inner_frame, outer_frame, validate_folds, write_folds)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cohort(cfg):
    return load_cohort(cfg)


@pytest.fixture(scope="module")
def folds(cohort):
    return make_folds(cohort.y, cohort.groups, 4, 4, SEED)


def _copy_folds(source: Folds) -> Folds:
    return Folds(
        outer=[(tr.copy(), te.copy()) for tr, te in source.outer],
        inner=[[(tr.copy(), te.copy()) for tr, te in splits] for splits in source.inner],
    )


def test_outer_frame_columns_counts_and_order(cohort, folds):
    frame = outer_frame(cohort, folds)
    assert list(frame.columns) == OUTER_COLUMNS
    assert len(frame) == 203
    np.testing.assert_array_equal(frame["session_id"], cohort.session_ids)
    np.testing.assert_array_equal(frame["subject_id"], cohort.subject_ids)
    np.testing.assert_array_equal(frame["y"], cohort.y)
    assert set(frame["outer_fold"]) == {0, 1, 2, 3}
    # The four assignments partition the cohort exactly once.
    counts = frame.groupby("outer_fold").size()
    assert counts.sum() == 203
    assert all(count >= 2 for count in counts)


def test_inner_frame_columns_counts_and_membership(cohort, folds):
    frame = inner_frame(cohort, folds)
    assert list(frame.columns) == INNER_COLUMNS
    assert len(frame) == 609
    assert set(frame["outer_fold"]) == {0, 1, 2, 3}
    assert set(frame["inner_fold"]) == {0, 1, 2, 3}
    # Every session appears exactly once per outer fold that trains on it: 3 rows.
    appearances = frame.groupby("session_id").size()
    np.testing.assert_array_equal(appearances.sort_index().to_numpy(), np.full(203, 3))
    outer = outer_frame(cohort, folds).set_index("session_id")["outer_fold"]
    for _, row in frame.iterrows():
        assert outer[row["session_id"]] != row["outer_fold"]  # only outer-train rows
    per_outer = frame.groupby("outer_fold")["session_id"].nunique()
    for k, (train, _) in enumerate(folds.outer):
        assert per_outer[k] == len(train)
        assert len(frame[frame["outer_fold"] == k]) == len(train)


def test_write_folds_matches_committed_files(cohort, folds, cfg, tmp_path):
    outer_path, inner_path, meta_path = write_folds(folds, cohort, tmp_path)
    assert outer_path.name == "outer_folds_seed42.csv"
    assert inner_path.name == "inner_folds_seed42.csv"
    assert meta_path.name == "fold_meta.yaml"
    pd.testing.assert_frame_equal(
        pd.read_csv(outer_path), pd.read_csv(cfg["folds"]["outer"]))
    pd.testing.assert_frame_equal(
        pd.read_csv(inner_path), pd.read_csv(cfg["folds"]["inner"]))
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["n_outer"] == 4 and meta["n_inner"] == 4
    assert meta["sessions"] == 203 and meta["subjects"] == 160
    assert meta["classes"] == {"CN": 129, "case": 74}
    assert meta["inner_rows"] == 609
    assert isinstance(meta["generator"], str) and "StratifiedGroupKFold" in meta["generator"]
    assert "hash" not in meta_path.read_text(encoding="utf-8").lower()


def test_committed_meta_is_present_and_has_no_code_hash(cfg):
    meta_path = cfg["folds"]["outer"].parent / "fold_meta.yaml"
    text = meta_path.read_text(encoding="utf-8")
    meta = yaml.safe_load(text)
    assert meta["seed"] == 42 and meta["n_outer"] == 4 and meta["n_inner"] == 4
    assert "hash" not in text.lower()


def test_validate_accepts_generated_folds(cohort, folds):
    validate_folds(folds, cohort)  # must not raise


def test_validate_rejects_broken_partition(cohort, folds):
    broken = _copy_folds(folds)
    train, test = broken.outer[0]
    broken.outer[0] = (train, test[:-1])
    with pytest.raises(ValueError, match="partition"):
        validate_folds(broken, cohort)


def test_validate_rejects_outer_subject_leakage(cohort, folds):
    broken = _copy_folds(folds)
    train, test = broken.outer[0]
    other_train, other_test = broken.outer[1]
    counts = pd.Series(cohort.subject_ids[test]).value_counts()
    subject = counts.index[counts >= 2][0]
    leaked = test[np.asarray(cohort.subject_ids[test] == subject)][0]
    # Swap one fold-0 test session with a fold-1 test session: the partition is preserved,
    # but the leaked subject now has a session in fold-0 test and another in fold-0 train.
    replacement = other_test[0]
    broken.outer[0] = (
        np.sort(np.append(train[train != replacement], leaked)),
        np.sort(np.append(test[test != leaked], replacement)),
    )
    broken.outer[1] = (
        np.sort(np.append(other_train[other_train != leaked], replacement)),
        np.sort(np.append(other_test[other_test != replacement], leaked)),
    )
    with pytest.raises(ValueError, match="subject leakage"):
        validate_folds(broken, cohort)


def test_validate_rejects_inner_subject_leakage(cohort, folds):
    broken = _copy_folds(folds)
    k = 0
    train_idx, _ = folds.outer[k]
    outside = np.asarray(cohort.subject_ids[train_idx])
    counts = pd.Series(outside).value_counts()
    subject = counts.index[counts >= 2][0]
    local = {position: index for index, position in enumerate(train_idx)}
    locations = sorted(local[position] for position in train_idx
                       if cohort.subject_ids[position] == subject)
    source = next(j for j, (_, test) in enumerate(broken.inner[k])
                  if locations[0] in set(test.tolist()))
    assert all(location in set(broken.inner[k][source][1].tolist()) for location in locations)
    destination = (source + 1) % len(broken.inner[k])
    n_local = len(train_idx)
    tests = [test.copy() for _, test in broken.inner[k]]
    tests[source] = np.setdiff1d(tests[source], [locations[0]])
    tests[destination] = np.sort(np.append(tests[destination], locations[0]))
    broken.inner[k] = [
        (np.setdiff1d(np.arange(n_local), test), test) for test in tests]
    with pytest.raises(ValueError, match="subject leakage"):
        validate_folds(broken, cohort)


def test_assert_same_folds_accepts_equal_and_rejects_different(cohort, folds):
    assert_same_folds(folds, _copy_folds(folds))
    broken = _copy_folds(folds)
    train, test = broken.outer[0]
    broken.outer[0] = (train[:-1], test)
    with pytest.raises(ValueError, match="differ"):
        assert_same_folds(folds, broken)
