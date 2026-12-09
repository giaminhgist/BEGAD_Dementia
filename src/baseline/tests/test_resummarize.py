"""resummarize rebuilds summaries from saved predictions without fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from baseline import cv, metrics, resummarize
from baseline import run as run_mod

THRESHOLD_CFG = {
    "primary": "constrained",
    "variants": {"youden": {"rule": "youden"},
                 "constrained": {"rule": "youden_constrained", "sen_min": 0.6, "spec_min": 0.2}},
}


def _make_experiment(tmp_path):
    rng = np.random.default_rng(5)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 2)
    subjects = np.array([f"p{i:02d}" for i in range(16)])
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "config.yaml").write_text(yaml.safe_dump(
        {"threshold": THRESHOLD_CFG, "models": {"lr": {}, "svm": {}}}, sort_keys=False), encoding="utf-8")
    draws = metrics.draws_from_predictions(subjects, y, 30, 1)
    metrics.save_bootstrap_draws(draws, exp / "bootstrap_draws.npz")
    expected = []
    for model in ("lr", "svm"):
        rows = []
        for seed in (0, 1):
            prob = rng.uniform(size=16)
            for variant, thr in (("youden", 0.5), ("constrained", 0.4)):
                for i in range(16):
                    rows.append({"seed": seed, "outer_fold": i % 2, "threshold_variant": variant,
                                 "session_id": f"s{i}", "subject_id": subjects[i],
                                 "y_true": int(y[i]), "prob": prob[i], "threshold": thr,
                                 "y_pred": int(prob[i] >= thr), "threshold_feasible": True})
        pred = pd.DataFrame(rows, columns=cv.PREDICTION_COLUMNS)
        best = pd.DataFrame({"seed": [0, 0, 1, 1], "outer_fold": [0, 1, 0, 1],
                             "params_json": "{}", "val_auc": [.7, .8, .75, .72]})
        (exp / model).mkdir()
        pred.to_csv(exp / model / "predictions.csv", index=False)
        best.to_csv(exp / model / "best_params.csv", index=False)
        # stale, pre-PPV outputs that must be overwritten
        pd.DataFrame({"seed": [0]}).to_csv(exp / model / "metrics_per_seed.csv", index=False)
        expected.append(run_mod.compute_summary(model, pred, best, draws, THRESHOLD_CFG))
    return exp, pd.concat(expected, ignore_index=True)


def test_resummarize_matches_run_code_paths(tmp_path):
    exp, expected = _make_experiment(tmp_path)
    assert resummarize.main(["--experiment", str(exp)]) == 0
    got = pd.read_csv(exp / "summary_all.csv")
    assert len(got) == 32 and list(got.columns) == run_mod.SUMMARY_COLUMNS
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)
    for model in ("lr", "svm"):
        per_model = pd.read_csv(exp / model / "summary.csv")
        pd.testing.assert_frame_equal(per_model, expected[expected["model"] == model]
                                      .reset_index(drop=True), check_dtype=False)
        mps = pd.read_csv(exp / model / "metrics_per_seed.csv")
        assert list(mps.columns) == cv.METRIC_COLUMNS and len(mps) == 4
    assert {"test_ppv", "test_npv"} <= set(got["metric"])


def test_resummarize_skips_clinical_baseline_dir(tmp_path, capsys):
    exp, expected = _make_experiment(tmp_path)
    resummarize.resummarize(exp)
    before = (exp / "summary_all.csv").read_bytes()
    clin = exp / "clinical_baseline"
    clin.mkdir()
    pd.read_csv(exp / "lr" / "predictions.csv").to_csv(clin / "predictions.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(clin / "summary.csv", index=False)
    clin_before = (clin / "summary.csv").read_bytes()
    resummarize.resummarize(exp)
    assert (exp / "summary_all.csv").read_bytes() == before
    assert not (pd.read_csv(exp / "summary_all.csv")["model"] == "clinical_baseline").any()
    assert (clin / "summary.csv").read_bytes() == clin_before
    assert "clinical_baseline: skipped" in capsys.readouterr().out
