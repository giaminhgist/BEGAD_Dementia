"""Tests for the experiment runner: summary maths, an end-to-end smoke and naming."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

from baseline import cv, metrics
from baseline import run as run_mod
from baseline.data import DEFAULT_CONFIG, load_config
from baseline.run import experiment_name, resolve_seeds


def _synthetic_predictions() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    sessions = [f"s{i:02d}" for i in range(8)]
    subjects = [f"p{i:02d}" for i in range(8)]
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    split = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int)
    rows = []
    for seed in (0, 1):
        for fold in (0, 1):
            indices = np.flatnonzero(split == fold)
            probs = rng.uniform(0.05, 0.95, size=len(indices))
            for variant, threshold in (("youden", 0.5), ("constrained", 0.4)):
                for position, prob in zip(indices, probs):
                    rows.append({
                        "seed": seed,
                        "outer_fold": int(fold),
                        "threshold_variant": variant,
                        "session_id": sessions[position],
                        "subject_id": subjects[position],
                        "y_true": int(y[position]),
                        "prob": float(prob),
                        "threshold": float(threshold),
                        "y_pred": int(prob >= threshold),
                        "threshold_feasible": True,
                    })
    return pd.DataFrame(rows, columns=cv.PREDICTION_COLUMNS)


def _pooled_metric(frame: pd.DataFrame, name: str) -> float:
    y = frame["y_true"].to_numpy()
    prediction = frame["y_pred"].to_numpy()
    tp = int(((prediction == 1) & (y == 1)).sum())
    tn = int(((prediction == 0) & (y == 0)).sum())
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if name == "auc":
        return float(roc_auc_score(y, frame["prob"].to_numpy(dtype=float)))
    if name == "acc":
        return (tp + tn) / len(y)
    if name == "sen":
        return tp / n_pos
    if name == "spec":
        return tn / n_neg
    if name == "ppv":
        return tp / int((prediction == 1).sum())
    if name == "npv":
        return tn / int((prediction == 0).sum())
    raise AssertionError(name)


def _temp_config(tmp_path) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["output_root"] = str(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return config


def test_experiment_name_default_and_override():
    now = datetime(2026, 12, 8, 15, 30)
    assert experiment_name(None, now=now) == "experiment_08_12_2026"
    assert experiment_name("custom_name", now=now) == "custom_name"
    assert experiment_name("experiment_01_01_2030", now=now) == "experiment_01_01_2030"
    assert "_smoke" not in experiment_name(None, now=now)


def test_resolve_seeds_uses_file_and_cli_override(tmp_path):
    config = _temp_config(tmp_path)
    cfg = load_config(config)
    assert resolve_seeds(cfg) == run_mod.load_seeds(cfg)
    assert len(resolve_seeds(cfg)) == 30
    assert resolve_seeds(cfg, [5, 6]) == [5, 6]
    # An invalid file is irrelevant when the CLI provides the seeds.
    missing = {**cfg, "seeds_file": tmp_path / "missing.yaml"}
    assert resolve_seeds(missing, [7]) == [7]


def test_summary_matches_manual_metrics_and_t_interval():
    predictions = _synthetic_predictions()
    best_params = pd.DataFrame({
        "seed": [0, 0, 1, 1],
        "outer_fold": [0, 1, 0, 1],
        "params_json": ["{}", "{}", "{}", "{}"],
        "val_auc": [0.70, 0.80, 0.75, np.nan],
    })
    draws = metrics.draws_from_predictions(
        predictions["subject_id"].to_numpy(),
        predictions["y_true"].to_numpy(),
        7,
        3,
    )
    threshold_cfg = {
        "primary": "constrained",
        "variants": {
            "youden": {"rule": "youden"},
            "constrained": {
                "rule": "youden_constrained", "sen_min": 0.6, "spec_min": 0.2},
        },
    }
    summary = run_mod.compute_summary(
        "lr", predictions, best_params, draws, threshold_cfg)

    assert list(summary.columns) == run_mod.SUMMARY_COLUMNS
    assert len(summary) == 16
    assert set(summary["metric"]) == {
        "test_auc", "test_acc", "test_sen", "test_spec", "test_ppv", "test_npv",
        "test_auc_foldmean", "val_auc"}
    assert set(summary["threshold_variant"]) == {"youden", "constrained"}

    for variant in ("youden", "constrained"):
        variant_rows = predictions[
            predictions["threshold_variant"] == variant]
        for metric_name in metrics.ALL_METRICS:
            direct = metrics.bootstrap_seed_mean_ci(
                y_true=variant_rows["y_true"].to_numpy(),
                prob=variant_rows["prob"].to_numpy(dtype=float),
                y_pred=variant_rows["y_pred"].to_numpy(),
                seeds=variant_rows["seed"].to_numpy(),
                subject_ids=variant_rows["subject_id"].to_numpy(),
                draws=draws,
                metric=metric_name,
            )
            row = summary[
                (summary["threshold_variant"] == variant)
                & (summary["metric"] == f"test_{metric_name}")].iloc[0]
            np.testing.assert_allclose(
                [row["mean"], row["ci_low"], row["ci_high"]],
                [direct["mean"], direct["ci_low"], direct["ci_high"]],
                rtol=1e-12, equal_nan=True)
            assert row["ci_method"] == metrics.BOOT_METHOD
            assert bool(row["primary"]) == (variant == "constrained")
            assert np.isnan(row["n_val_values"])
            manual = np.mean([
                _pooled_metric(
                    variant_rows[variant_rows["seed"] == seed], metric_name)
                for seed in (0, 1)])
            np.testing.assert_allclose(row["mean"], manual, rtol=1e-12)

        seed_means = []
        for seed in (0, 1):
            seed_rows = variant_rows[variant_rows["seed"] == seed]
            seed_means.append(np.mean([
                roc_auc_score(group["y_true"], group["prob"])
                for _, group in seed_rows.groupby("outer_fold")]))
        foldmean = summary[
            (summary["threshold_variant"] == variant)
            & (summary["metric"] == "test_auc_foldmean")].iloc[0]
        np.testing.assert_allclose(foldmean["mean"], np.mean(seed_means), rtol=1e-12)
        assert np.isnan(foldmean["ci_low"])
        assert np.isnan(foldmean["ci_high"])
        assert foldmean["ci_method"] == "descriptive_no_ci"

    values = np.array([0.70, 0.80, 0.75])
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, 2) * sd / np.sqrt(3))
    for variant in ("youden", "constrained"):
        row = summary[
            (summary["threshold_variant"] == variant)
            & (summary["metric"] == "val_auc")].iloc[0]
        np.testing.assert_allclose(row["mean"], mean, rtol=1e-12)
        np.testing.assert_allclose(row["ci_low"], mean - half, rtol=1e-12)
        np.testing.assert_allclose(row["ci_high"], mean + half, rtol=1e-12)
        assert row["n_val_values"] == 3
        np.testing.assert_allclose(row["val_auc_sd"], sd, rtol=1e-12)
        assert row["ci_method"] == metrics.VAL_METHOD
        assert bool(row["primary"]) == (variant == "constrained")


def test_end_to_end_lr_smoke(tmp_path):
    config = _temp_config(tmp_path)

    run_mod.main(["--config", str(config), "--smoke", "--models", "lr", "--exp-name", "e2e"])

    exp = tmp_path / "e2e"
    assert sorted(p.name for p in exp.iterdir()) == [
        "bootstrap_draws.npz", "config.yaml", "lr", "seeds.yaml", "summary_all.csv"]
    assert sorted(p.name for p in (exp / "lr").iterdir()) == [
        "best_params.csv", "metrics_per_seed.csv", "models", "predictions.csv",
        "summary.csv", "thresholds.csv", "weights"]
    assert sorted(p.name for p in (exp / "lr" / "models").iterdir()) == [
        f"lr_seed{seed}_fold{k}.joblib" for seed in (0, 1) for k in range(4)]
    assert sorted(p.name for p in (exp / "lr" / "weights").iterdir()) == [
        f"lr_seed{seed}_fold{k}.{extension}"
        for seed in (0, 1) for k in range(4) for extension in ("json", "npz")]
    predictions = pd.read_csv(exp / "lr" / "predictions.csv")
    assert len(predictions) == 2 * 203 * 2  # 2 seeds x 203 sessions x 2 variants = 812
    assert set(predictions["seed"]) == {0, 1}
    import joblib

    bundle = joblib.load(exp / "lr" / "models" / "lr_seed0_fold0.joblib")
    with np.load(exp / "lr" / "weights" / "lr_seed0_fold0.npz") as weights:
        assert set(weights.files) == {"coef_", "intercept_", "classes_", "n_features_in_"}
        np.testing.assert_array_equal(
            weights["coef_"], bundle["pipeline"].named_steps["clf"].coef_)
        np.testing.assert_array_equal(
            weights["intercept_"], bundle["pipeline"].named_steps["clf"].intercept_)
    assert len(pd.read_csv(exp / "lr" / "thresholds.csv")) == 2 * 4 * 2
    assert len(pd.read_csv(exp / "lr" / "best_params.csv")) == 2 * 4
    assert len(pd.read_csv(exp / "lr" / "metrics_per_seed.csv")) == 2 * 2
    summary_all = pd.read_csv(exp / "summary_all.csv")
    assert list(summary_all.columns) == run_mod.SUMMARY_COLUMNS
    assert len(summary_all) == 16
    pd.testing.assert_frame_equal(summary_all, pd.read_csv(exp / "lr" / "summary.csv"))
    assert yaml.safe_load((exp / "seeds.yaml").read_text(encoding="utf-8")) == {"seeds": [0, 1]}
    with np.load(exp / "bootstrap_draws.npz") as draws:
        assert draws["counts"].shape == (50, 160)
        assert int(draws["rng_seed"]) == 20261202
    with pytest.raises(FileExistsError):
        run_mod.main(["--config", str(config), "--smoke", "--models", "lr",
                      "--exp-name", "e2e"])
