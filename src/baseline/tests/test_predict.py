"""Test for the inference CLI."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline.predict import main, predict_frame

FEATURES = ["f0", "f1", "f2", "f3"]


def _dataset():
    rng = np.random.default_rng(20261204)
    X = rng.normal(size=(48, len(FEATURES)))
    y = (X[:, 0] + 0.4 * rng.normal(size=len(X)) > 0).astype(int)
    pipeline = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(solver="liblinear", max_iter=500))]).fit(X, y)
    bundle = {"model": "lr", "seed": 0, "outer_fold": 0, "pipeline": pipeline,
              "feature_names": list(FEATURES),
              "thresholds": {"youden": 0.35, "constrained": 0.55},
              "primary_variant": "constrained"}
    frame = pd.DataFrame(X, columns=FEATURES)
    frame.insert(0, "subject_id", [f"p{i:03d}" for i in range(len(X))])
    frame.insert(0, "session_id", [f"s{i:03d}" for i in range(len(X))])
    frame.insert(0, "extra", np.arange(len(X)))
    return bundle, pipeline, frame


def test_cli_reorders_features_and_matches_predict_proba(tmp_path):
    bundle, pipeline, frame = _dataset()
    artifact = tmp_path / "lr_seed0_fold0.joblib"
    joblib.dump(bundle, artifact, compress=3)
    input_path = tmp_path / "input.csv"
    frame.loc[:, ["extra", "f2", "session_id", "f0", "f3", "subject_id", "f1"]].to_csv(
        input_path, index=False)
    output_path = tmp_path / "predictions.csv"

    assert main(["--artifact", str(artifact), "--input", str(input_path),
                 "--output", str(output_path), "--variant", "youden"]) == 0

    out = pd.read_csv(output_path)
    assert list(out.columns) == [
        "session_id", "subject_id", "prob", "threshold", "threshold_variant", "y_pred"]
    np.testing.assert_array_equal(out["session_id"], frame["session_id"])
    expected = pipeline.predict_proba(frame.loc[:, FEATURES].to_numpy())[:, 1]
    np.testing.assert_allclose(out["prob"], expected, rtol=0, atol=0)
    assert out["threshold_variant"].eq("youden").all()
    np.testing.assert_array_equal(out["y_pred"], (expected >= 0.35).astype(int))


def test_default_variant_is_primary_and_threshold_override_is_custom():
    bundle, _, frame = _dataset()
    default = predict_frame(bundle, frame)
    assert default["threshold_variant"].eq("constrained").all()
    np.testing.assert_allclose(default["threshold"], 0.55)
    custom = predict_frame(bundle, frame, threshold=0.5)
    assert custom["threshold_variant"].eq("custom").all()
    np.testing.assert_array_equal(custom["y_pred"], (custom["prob"] >= 0.5).astype(int))
