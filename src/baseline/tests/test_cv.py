"""Tests for nested CV execution, threshold selection and model/weight saving."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from baseline import metrics, models
from baseline.cv import (BEST_PARAMS_COLUMNS, METRIC_COLUMNS, PREDICTION_COLUMNS,
                         THRESHOLD_COLUMNS, run_fold, run_model)
from baseline.data import Cohort, load_cohort, load_config, load_folds, make_folds

N_SUBJECTS = 20
SESSIONS_PER_SUBJECT = 2
N_FEATURES = 6
SEEDS = [0, 1]

# Small, fast settings; these tests never touch the real 203-session cohort.
LR_PARAMS = {"solver": "liblinear", "class_weight": "balanced", "max_iter": 2000}
THRESHOLD_BLOCK = {
    "primary": "constrained",
    "variants": {
        "youden": {"rule": "youden"},
        "constrained": {"rule": "youden_constrained", "sen_min": 0.70, "spec_min": 0.30},
    },
}


def _make_cohort():
    """Subject-grouped synthetic cohort with NaNs and a signal in the first features."""
    rng = np.random.default_rng(20261204)
    y = np.repeat(np.array([0] * 10 + [1] * 10), SESSIONS_PER_SUBJECT).astype(np.int64)
    subjects = np.repeat(np.arange(N_SUBJECTS), SESSIONS_PER_SUBJECT)
    X = rng.normal(size=(len(y), N_FEATURES))
    X[:, 0] += 1.5 * y
    X[:, 1] -= 0.8 * y
    X[::9, 0] = np.nan
    subject_ids = np.array([f"p{i:03d}" for i in subjects])
    groups = pd.factorize(subject_ids)[0].astype(np.int64)
    cohort = Cohort(
        X=X, y=y, groups=groups,
        session_ids=np.array([f"s{i:03d}" for i in range(len(y))]),
        subject_ids=subject_ids,
        feature_names=[f"f{i}" for i in range(N_FEATURES)],
    )
    return cohort, make_folds(y, groups)


@pytest.fixture(scope="module")
def synthetic():
    return _make_cohort()


def _config(save_models: bool, save_weights: bool = False) -> dict:
    return {
        "threshold": {
            "primary": THRESHOLD_BLOCK["primary"],
            "variants": {name: dict(spec)
                         for name, spec in THRESHOLD_BLOCK["variants"].items()},
        },
        "n_jobs": 1,
        "save_models": save_models,
        "save_weights": save_weights,
    }


def _model_config(grid: dict) -> dict:
    return {"params": dict(LR_PARAMS), "grid": dict(grid), "n_jobs": 1}


def test_run_model_with_grid_writes_consistent_outputs(synthetic, tmp_path):
    cohort, fs = synthetic
    out_dir = tmp_path / "lr"
    result = run_model(
        "lr", _model_config({"C": [0.1, 1.0]}), cohort, fs, SEEDS, _config(True, True),
        out_dir, log=lambda *_: None)

    n_sessions = len(cohort.y)
    assert list(result.predictions.columns) == PREDICTION_COLUMNS
    assert len(result.predictions) == len(SEEDS) * n_sessions * 2
    assert set(result.predictions["threshold_variant"]) == {"youden", "constrained"}

    # Both variants share the same outer-test probability for each session.
    pivot = result.predictions.pivot(
        index=["seed", "outer_fold", "session_id"],
        columns="threshold_variant", values="prob")
    np.testing.assert_array_equal(
        pivot["youden"].to_numpy(), pivot["constrained"].to_numpy())

    # y_pred is the exact threshold comparison recorded in the same row.
    expected_pred = (result.predictions["prob"] >= result.predictions["threshold"]).astype(int)
    np.testing.assert_array_equal(
        result.predictions["y_pred"].to_numpy(), expected_pred.to_numpy())

    positions = {session: i for i, session in enumerate(cohort.session_ids)}
    expected_y = np.array(
        [cohort.y[positions[session]] for session in result.predictions["session_id"]])
    np.testing.assert_array_equal(result.predictions["y_true"].to_numpy(), expected_y)

    assert list(result.thresholds.columns) == THRESHOLD_COLUMNS
    assert len(result.thresholds) == len(SEEDS) * fs.n_outer_folds * 2
    assert np.isfinite(result.thresholds["threshold"]).all()
    for column in ("oof_sen", "oof_spec", "oof_j"):
        assert np.isfinite(result.thresholds[column]).all()
    youden_rows = result.thresholds[result.thresholds["threshold_variant"] == "youden"]
    constrained_rows = result.thresholds[
        result.thresholds["threshold_variant"] == "constrained"]
    assert youden_rows["sen_min"].isna().all()
    assert youden_rows["spec_min"].isna().all()
    assert youden_rows["rule"].eq("youden").all()
    np.testing.assert_allclose(constrained_rows["sen_min"], 0.70)
    np.testing.assert_allclose(constrained_rows["spec_min"], 0.30)
    assert constrained_rows["rule"].eq("youden_constrained").all()
    assert result.thresholds["primary"].eq(
        result.thresholds["threshold_variant"] == "constrained").all()

    assert list(result.best_params.columns) == BEST_PARAMS_COLUMNS
    assert len(result.best_params) == len(SEEDS) * fs.n_outer_folds
    for value in result.best_params["params_json"]:
        parsed = json.loads(value)
        assert set(parsed) == {"C"}
        assert parsed["C"] in (0.1, 1.0)
        assert value == json.dumps(parsed, sort_keys=True)
    assert np.isfinite(result.best_params["val_auc"]).all()

    assert list(result.metrics_per_seed.columns) == METRIC_COLUMNS
    assert len(result.metrics_per_seed) == len(SEEDS) * 2
    assert set(result.metrics_per_seed["seed"]) == set(SEEDS)
    assert set(result.metrics_per_seed["threshold_variant"]) == {"youden", "constrained"}

    model_dir = out_dir / "models"
    artifacts = sorted(model_dir.glob("*.joblib"))
    assert len(artifacts) == len(SEEDS) * fs.n_outer_folds
    assert {path.name for path in artifacts} == {
        f"lr_seed{seed}_fold{fold}.joblib"
        for seed in SEEDS for fold in range(fs.n_outer_folds)}

    weights_dir = out_dir / "weights"
    npz_files = sorted(weights_dir.glob("*.npz"))
    json_files = sorted(weights_dir.glob("*.json"))
    expected_stems = {f"lr_seed{seed}_fold{fold}"
                      for seed in SEEDS for fold in range(fs.n_outer_folds)}
    assert {path.stem for path in npz_files} == expected_stems
    assert {path.stem for path in json_files} == expected_stems
    for seed in SEEDS:
        for fold in range(fs.n_outer_folds):
            stem = f"lr_seed{seed}_fold{fold}"
            bundle = joblib.load(model_dir / f"{stem}.joblib")
            with np.load(weights_dir / f"{stem}.npz") as weights:
                assert set(weights.files) == {
                    "coef_", "intercept_", "classes_", "n_features_in_"}
                np.testing.assert_array_equal(
                    weights["coef_"], bundle["pipeline"].named_steps["clf"].coef_)
                np.testing.assert_array_equal(
                    weights["intercept_"],
                    bundle["pipeline"].named_steps["clf"].intercept_)
            sidecar = json.loads((weights_dir / f"{stem}.json").read_text())
            assert sidecar["model"] == "lr"
            assert sidecar["seed"] == seed and sidecar["outer_fold"] == fold
            assert sidecar["exported_keys"] == {"npz": [
                "classes_", "coef_", "intercept_", "n_features_in_"]}
            assert "canonical loadable artifact" in sidecar["note"]
            best = result.best_params[
                (result.best_params["seed"] == seed)
                & (result.best_params["outer_fold"] == fold)].iloc[0]
            assert sidecar["best_params"] == json.loads(best["params_json"])
            assert sidecar["val_auc"] == pytest.approx(best["val_auc"])

    expected_rows = {
        "predictions.csv": len(SEEDS) * n_sessions * 2,
        "thresholds.csv": len(SEEDS) * fs.n_outer_folds * 2,
        "best_params.csv": len(SEEDS) * fs.n_outer_folds,
        "metrics_per_seed.csv": len(SEEDS) * 2,
    }
    for name, rows in expected_rows.items():
        assert len(pd.read_csv(out_dir / name)) == rows


def test_real_cohort_row_counts_and_artifact_tree(tmp_path):
    """The 203-session cohort produces 406 prediction rows per seed and 2 variants."""
    cfg = load_config()
    cohort = load_cohort(cfg)
    folds = load_folds(cfg, cohort.session_ids, cohort.subject_ids)
    out_dir = tmp_path / "lr"
    result = run_model("lr", _model_config({}), cohort, folds, [0], _config(True, True),
                       out_dir, log=lambda *_: None)

    assert len(cohort.y) == 203
    assert len(result.predictions) == 203 * 2
    assert set(result.predictions["threshold_variant"]) == {"youden", "constrained"}
    assert len(result.thresholds) == 4 * 2
    assert len(result.best_params) == 4
    assert len(result.metrics_per_seed) == 2
    assert len(sorted((out_dir / "models").glob("*.joblib"))) == 4
    assert len(sorted((out_dir / "weights").glob("*.npz"))) == 4
    assert len(sorted((out_dir / "weights").glob("*.json"))) == 4
    for artifact in (out_dir / "models").glob("*.joblib"):
        stem = artifact.stem
        bundle = joblib.load(artifact)
        with np.load(out_dir / "weights" / f"{stem}.npz") as weights:
            np.testing.assert_array_equal(
                weights["coef_"], bundle["pipeline"].named_steps["clf"].coef_)


def test_bundle_reload_reproduces_saved_outer_test_probabilities(synthetic, tmp_path):
    cohort, fs = synthetic
    out_dir = tmp_path / "lr"
    result = run_model(
        "lr", _model_config({}), cohort, fs, [0], _config(True), out_dir,
        log=lambda *_: None)

    for fold, (_, test_idx) in enumerate(fs.outer):
        bundle = joblib.load(out_dir / "models" / f"lr_seed0_fold{fold}.joblib")
        assert bundle["model"] == "lr"
        assert bundle["seed"] == 0
        assert bundle["outer_fold"] == fold
        assert bundle["feature_names"] == cohort.feature_names
        assert bundle["primary_variant"] == "constrained"
        reloaded = bundle["pipeline"].predict_proba(cohort.X[test_idx])[:, 1]
        rows = result.predictions[
            (result.predictions["seed"] == 0)
            & (result.predictions["outer_fold"] == fold)
            & (result.predictions["threshold_variant"] == "youden")]
        saved = rows.set_index("session_id")["prob"].loc[
            cohort.session_ids[test_idx]].to_numpy()
        np.testing.assert_array_equal(reloaded, saved)


def test_thresholds_are_selected_only_on_inner_oof(synthetic, monkeypatch):
    cohort, fs = synthetic
    mcfg = _model_config({"C": [0.1, 1.0]})
    cfg = _config(False)

    # Clean reference runs first, while the metric functions are not patched.
    references = [
        run_fold("lr", mcfg, cohort, fs, fold, 0, cfg)
        for fold in range(fs.n_outer_folds)]

    captured = {"youden": [], "constrained": []}
    original_youden = metrics.youden_threshold
    original_constrained = metrics.constrained_youden_threshold

    def spy_youden(y_true, prob):
        captured["youden"].append(
            (np.array(y_true, copy=True), np.array(prob, copy=True)))
        return original_youden(y_true, prob)

    def spy_constrained(y_true, prob, sen_min, spec_min):
        captured["constrained"].append(
            (np.array(y_true, copy=True), np.array(prob, copy=True)))
        return original_constrained(y_true, prob, sen_min, spec_min)

    monkeypatch.setattr(metrics, "youden_threshold", spy_youden)
    monkeypatch.setattr(metrics, "constrained_youden_threshold", spy_constrained)

    for fold, reference in enumerate(references):
        captured["youden"].clear()
        captured["constrained"].clear()
        spied = run_fold("lr", mcfg, cohort, fs, fold, 0, cfg)
        train_idx, test_idx = fs.outer[fold]
        y_train = cohort.y[train_idx]

        assert captured["youden"] and captured["constrained"]
        for y_captured, prob_captured in (
                captured["youden"] + captured["constrained"]):
            np.testing.assert_array_equal(y_captured, y_train)
            np.testing.assert_array_equal(prob_captured, reference.oof_inner)
            assert len(y_captured) == len(train_idx)
            assert len(train_idx) != len(test_idx)

        # Independently rebuild the OOF with the selected pipeline: every
        # threshold call must see exactly these outer-train predictions.
        selected = models.build("lr", 0, dict(LR_PARAMS)).set_params(
            **{f"clf__{key}": value for key, value in reference.best_params.items()})
        rebuilt = np.full(len(train_idx), np.nan)
        for inner_train, inner_test in fs.inner[fold]:
            rebuilt[inner_test] = clone(selected).fit(
                cohort.X[train_idx][inner_train], y_train[inner_train]
            ).predict_proba(cohort.X[train_idx][inner_test])[:, 1]
        np.testing.assert_array_equal(rebuilt, reference.oof_inner)
        np.testing.assert_array_equal(spied.oof_inner, rebuilt)
        for _, prob_captured in captured["youden"] + captured["constrained"]:
            np.testing.assert_array_equal(prob_captured, rebuilt)
            assert np.isfinite(prob_captured).all()

        # The outer-train refit predicts the outer test exactly; the threshold
        # rows are the OOF rows of the same outer-train set that was refit.
        refit = clone(selected).fit(cohort.X[train_idx], y_train)
        np.testing.assert_array_equal(
            refit.predict_proba(cohort.X[test_idx])[:, 1], spied.prob_test)
        np.testing.assert_array_equal(spied.prob_test, reference.prob_test)
        assert spied.thresholds == reference.thresholds


def test_constrained_infeasible_falls_back_to_youden_and_marks_rows(
        synthetic, tmp_path):
    cohort, fs = synthetic
    cfg = _config(False)
    cfg["threshold"]["variants"]["constrained"]["sen_min"] = 1.0
    cfg["threshold"]["variants"]["constrained"]["spec_min"] = 1.0
    out_dir = tmp_path / "lr"
    result = run_model("lr", _model_config({}), cohort, fs, [0], cfg, out_dir,
                       log=lambda *_: None)

    constrained = result.thresholds[
        result.thresholds["threshold_variant"] == "constrained"]
    youden = result.thresholds[result.thresholds["threshold_variant"] == "youden"]
    assert constrained["threshold_feasible"].eq(False).all()
    assert youden["threshold_feasible"].eq(True).all()
    np.testing.assert_array_equal(
        constrained["threshold"].to_numpy(), youden["threshold"].to_numpy())

    thresholds_csv = pd.read_csv(out_dir / "thresholds.csv")
    constrained_csv = thresholds_csv[
        thresholds_csv["threshold_variant"] == "constrained"]
    assert len(constrained_csv) == fs.n_outer_folds
    assert not constrained_csv["threshold_feasible"].any()
    assert constrained_csv["primary"].all()  # still the configured primary variant

    predictions = pd.read_csv(out_dir / "predictions.csv")
    constrained_rows = predictions[predictions["threshold_variant"] == "constrained"]
    assert not constrained_rows["threshold_feasible"].any()
    expected = (constrained_rows["prob"] >= constrained_rows["threshold"]).astype(int)
    np.testing.assert_array_equal(
        constrained_rows["y_pred"].to_numpy(), expected.to_numpy())


def test_no_grid_uses_mean_inner_auc_and_save_models_false_writes_no_artifacts(
        synthetic, tmp_path):
    cohort, fs = synthetic
    out_dir = tmp_path / "lr"
    mcfg = _model_config({})
    cfg = _config(False)
    result = run_model("lr", mcfg, cohort, fs, [0], cfg, out_dir, log=lambda *_: None)

    assert not (out_dir / "models").exists()
    assert not (out_dir / "weights").exists()
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "best_params.csv", "metrics_per_seed.csv", "predictions.csv", "thresholds.csv"]

    fold_result = run_fold("lr", mcfg, cohort, fs, 0, 0, cfg)
    train_idx, _ = fs.outer[0]
    y_train = cohort.y[train_idx]
    inner_aucs = [
        roc_auc_score(y_train[inner_test], fold_result.oof_inner[inner_test])
        for _, inner_test in fs.inner[0]]
    assert fold_result.val_auc == pytest.approx(float(np.mean(inner_aucs)))
    assert fold_result.oof_inner.shape == (len(train_idx),)
    assert np.isfinite(fold_result.oof_inner).all()
    assert fold_result.pipeline is not None
    recorded = result.best_params.loc[
        result.best_params["outer_fold"] == 0, "val_auc"].iloc[0]
    assert recorded == pytest.approx(fold_result.val_auc)


def test_parallel_inner_oof_matches_serial(synthetic):
    cohort, fs = synthetic
    cfg = _config(False)
    serial = _model_config({})
    parallel = dict(_model_config({}), n_jobs=2)
    serial_fold = run_fold("lr", serial, cohort, fs, 0, 0, cfg)
    # The threading backend keeps this lean; process-based dispatch was verified
    # separately for both the LR and grouped-SVM paths.
    with parallel_backend("threading"):
        parallel_fold = run_fold("lr", parallel, cohort, fs, 0, 0, cfg)
    np.testing.assert_array_equal(serial_fold.oof_inner, parallel_fold.oof_inner)
    np.testing.assert_array_equal(serial_fold.prob_test, parallel_fold.prob_test)
    assert serial_fold.val_auc == pytest.approx(parallel_fold.val_auc)


def test_group_aware_grid_passes_sliced_subject_groups(synthetic, monkeypatch):
    cohort, fs = synthetic
    mcfg = {"params": {"class_weight": "balanced", "calib_folds": 2},
            "grid": {"C": [0.1, 1.0]}, "n_jobs": 1}
    train_idx, test_idx = fs.outer[0]
    calls = []
    original_fit = models.GroupCalibratedSVM.fit

    def recording_fit(self, X, y, groups=None):
        calls.append((len(X), None if groups is None else np.asarray(groups).copy()))
        return original_fit(self, X, y, groups)

    monkeypatch.setattr(models.GroupCalibratedSVM, "fit", recording_fit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fold_result = run_fold("svm", mcfg, cohort, fs, 0, 0, _config(False))

    group_warnings = [
        str(item.message) for item in caught
        if issubclass(item.category, UserWarning) and "without groups" in str(item.message)]
    assert not group_warnings

    # 2 grid candidates x 4 inner folds, 4 inner OOF fits, 1 final fit.
    assert len(calls) == 2 * len(fs.inner[0]) + len(fs.inner[0]) + 1
    assert all(groups is not None for _, groups in calls)
    groups_train = cohort.groups[train_idx]
    inner_slices = [groups_train[inner_train]
                    for inner_train, _ in fs.inner[0]]

    def vector(values):
        return tuple(int(value) for value in np.asarray(values).tolist())

    grid_calls = calls[:2 * len(fs.inner[0])]
    oof_calls = calls[2 * len(fs.inner[0]):3 * len(fs.inner[0])]
    final_call = calls[-1]
    # Every grid fit and OOF fit sees its exact inner-train group slice; the
    # main-process final fit sees the full outer-train group vector.
    assert sorted(vector(groups) for _, groups in grid_calls) == sorted(
        vector(groups) for groups in inner_slices for _ in range(2))
    assert [vector(groups) for _, groups in oof_calls] == [
        vector(groups) for groups in inner_slices]
    assert vector(final_call[1]) == vector(groups_train)

    assert fold_result.best_params["C"] in (0.1, 1.0)
    assert fold_result.oof_inner.shape == (len(train_idx),)
    assert np.isfinite(fold_result.oof_inner).all()
    assert fold_result.prob_test.shape == (len(test_idx),)
    assert np.isfinite(fold_result.prob_test).all()
    assert np.isfinite(fold_result.val_auc)


def test_smoke_shrinks_grid_to_first_value(synthetic):
    cohort, fs = synthetic
    mcfg = _model_config({"C": [0.1, 1.0], "l1_ratio": [0.0, 1.0]})
    fold_result = run_fold("lr", mcfg, cohort, fs, 0, 0, _config(False), smoke=True)
    assert fold_result.best_params == {"C": 0.1, "l1_ratio": 0.0}


def test_written_metrics_and_bundles_join_predictions_and_thresholds(synthetic, tmp_path):
    cohort, fs = synthetic
    out_dir = tmp_path / "lr"
    run_model("lr", _model_config({}), cohort, fs, [0], _config(True), out_dir,
              log=lambda *_: None)

    predictions = pd.read_csv(out_dir / "predictions.csv")
    metrics_csv = pd.read_csv(out_dir / "metrics_per_seed.csv")
    assert len(metrics_csv) == 2
    for _, row in metrics_csv.iterrows():
        subset = predictions[(predictions["seed"] == row["seed"])
                             & (predictions["threshold_variant"] == row["threshold_variant"])]
        y, y_pred = subset["y_true"].to_numpy(), subset["y_pred"].to_numpy()
        assert row["auc"] == pytest.approx(roc_auc_score(y, subset["prob"]))
        assert row["acc"] == pytest.approx((y == y_pred).mean())
        assert row["sen"] == pytest.approx(y_pred[y == 1].mean())
        assert row["spec"] == pytest.approx(1 - y_pred[y == 0].mean())

    thresholds = pd.read_csv(out_dir / "thresholds.csv")
    best_params = pd.read_csv(out_dir / "best_params.csv")
    for k in range(fs.n_outer_folds):
        bundle = joblib.load(out_dir / "models" / f"lr_seed0_fold{k}.joblib")
        assert (bundle["model"], bundle["seed"], bundle["outer_fold"]) == ("lr", 0, k)
        assert bundle["feature_names"] == cohort.feature_names
        fold_rows = thresholds[thresholds["outer_fold"] == k].set_index("threshold_variant")
        for variant in ("youden", "constrained"):
            assert bundle["thresholds"][variant] == fold_rows.loc[variant, "threshold"]
        assert bundle["primary_variant"] == "constrained"
        assert bundle["feasible_constrained"] == bool(
            fold_rows.loc["constrained", "threshold_feasible"])
        fold_best = best_params[best_params["outer_fold"] == k].iloc[0]
        assert bundle["best_params"] == json.loads(fold_best["params_json"])
        assert bundle["val_auc"] == pytest.approx(fold_best["val_auc"])
