"""Clinical Baseline: fixed MMSE <= 28 rule, evaluated on sessions with an MMSE."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baseline import clinical, metrics
from baseline.data import REPO_ROOT

EXPERIMENT = REPO_ROOT / "output/baseline/experiment_08_12_2026"
CFG = {"mmse_col": "mmse", "cutoff": 28, "rule": "<=", "threshold_variant": "mmse_le_28",
       "positive_codes": [1, 2]}


def _toy():
    cohort = pd.DataFrame({"session_id": list("abcdef"),
                           "subject_id": ["s1", "s1", "s2", "s3", "s4", "s5"],
                           "group_code": [0, 1, 0, 2, 0, 1]})
    parts = pd.DataFrame({"session_id": list("abcdef"),
                          "mmse": [30, 28, 29, np.nan, 27, 29]})
    folds = pd.DataFrame({"session_id": list("abcdef"), "outer_fold": [0, 1, 2, 3, 0, 1]})
    return cohort, parts, folds


def test_rule_direction():
    assert clinical.clinical_predict([28, 29, 27, 30], 28, "<=").tolist() == [1, 0, 1, 0]


def test_missing_mmse_excluded_and_schema():
    pred = clinical.build_predictions(*_toy(), CFG)
    assert pred["session_id"].tolist() == list("abcef")
    assert pred["y_pred"].tolist() == [0, 1, 0, 1, 0]
    assert (pred["prob"] == pred["y_pred"]).all() and (pred["threshold"] == 0.5).all()
    assert pred["threshold_feasible"].all() and (pred["seed"] == 0).all()
    ref = pd.read_csv(EXPERIMENT / "lr/predictions.csv", nrows=1)
    assert list(pred.columns) == list(ref.columns)


def test_restrict_draws_keeps_stored_counts():
    cohort, parts, folds = _toy()
    cohort = cohort[cohort["group_code"].isin([0, 1, 2])]
    pred = clinical.build_predictions(cohort, parts, folds, CFG)  # s3 has no MMSE
    full = metrics.draws_from_predictions(cohort["subject_id"], [0, 1, 0, 1, 0, 1], 50, 3)
    sub = clinical.restrict_draws(full, pred["subject_id"])
    assert "s3" not in sub["subjects"].tolist()
    idx = full["subjects"].tolist().index("s4")
    j = sub["subjects"].tolist().index("s4")
    assert (sub["counts"][:, j] == full["counts"][:, idx]).all()


@pytest.fixture(scope="module")
def real():
    cfg = clinical.load_clinical_config()
    cohort = pd.read_csv(cfg["data_path"], usecols=["session_id", "subject_id", "group_code"])
    parts = pd.read_csv(REPO_ROOT / cfg["source_path"])
    cohort = cohort[cohort["group_code"].isin([0, 1, 2])]
    pred = clinical.build_predictions(cohort, parts, pd.read_csv(cfg["outer"]), cfg)
    draws = clinical.load_draws(EXPERIMENT / "bootstrap_draws.npz")
    return pred, draws


def test_real_counts(real):
    pred, _ = real
    assert (len(pred), int((pred.y_true == 0).sum()), int(pred.y_true.sum())) == (186, 129, 57)


def test_auc_is_mean_of_sen_spec(real):
    pred, draws = real
    s = clinical.compute_summary(pred, draws, "clinical_baseline", "mmse_le_28").set_index("metric")
    assert s.loc["test_auc", "mean"] == pytest.approx(
        (s.loc["test_sen", "mean"] + s.loc["test_spec", "mean"]) / 2)
    assert s.loc["test_sen", "mean"] == pytest.approx(0.772, abs=1e-3)


def test_ci_deterministic_and_schema(real):
    pred, draws = real
    a = clinical.compute_summary(pred, draws, "clinical_baseline", "mmse_le_28")
    b = clinical.compute_summary(pred, draws, "clinical_baseline", "mmse_le_28")
    pd.testing.assert_frame_equal(a, b)
    ref = pd.read_csv(EXPERIMENT / "lr/summary.csv", nrows=1)
    assert list(a.columns) == list(ref.columns)
    assert a["ci_low"].notna()[a["metric"] != "test_auc_foldmean"].all()


def test_ci_values_pinned(real):
    pred, draws = real
    s = clinical.compute_summary(pred, draws, "clinical_baseline", "mmse_le_28").set_index("metric")
    expected = {"test_auc": (0.699918, 0.630847, 0.768841), "test_acc": (0.672043, 0.602092, 0.740741),
                "test_sen": (0.771930, 0.672407, 0.870370), "test_spec": (0.627907, 0.544102, 0.714286),
                "test_ppv": (0.478261, 0.396034, 0.565217), "test_npv": (0.861702, 0.797977, 0.923077)}
    for metric, values in expected.items():
        got = s.loc[metric, ["mean", "ci_low", "ci_high"]].to_numpy(dtype=float)
        assert got == pytest.approx(values, abs=1e-6), metric
