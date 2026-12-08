"""Tests for the inspectable weight exports and their round-trip against joblib."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline import export, models
from baseline.fnn import FNNClassifier

N_FEATURES = 8
MODEL_PARAMS = {
    "lr": {"solver": "liblinear", "class_weight": "balanced", "max_iter": 2000},
    "svm": {"class_weight": "balanced", "calib_folds": 3},
    "rf": {"n_estimators": 7, "n_jobs": 1},
    "knn": {"n_neighbors": 3},
    "kmeans": {"n_clusters": 3},
    "fnn": {"hidden": [8], "max_epochs": 6, "patience": 2, "fixed_epochs": 2,
            "batch_size": 16},
}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261204)
    y = np.repeat(np.array([0] * 16 + [1] * 8), 2).astype(np.int64)
    groups = np.repeat(np.arange(24), 2)
    X = rng.normal(size=(len(y), N_FEATURES))
    X[:, 0] += 1.4 * y
    X[:, 1] -= 0.9 * y
    X[:, 2] = 5.0
    X[::7, 0] = np.nan
    X[1::9, 1] = np.nan
    return X, y, groups


def _fit(name, data):
    X, y, groups = data
    pipe = models.build(name, 0, MODEL_PARAMS[name])
    if name in models.GROUP_AWARE:
        pipe.fit(X, y, clf__groups=groups)
    else:
        pipe.fit(X, y)
    return pipe


def _write(tmp_path, name, pipeline, best_params=None, val_auc=0.71):
    return export.export_fold_weights(
        name, pipeline, [f"f{i}" for i in range(N_FEATURES)], tmp_path / "weights",
        seed=3, outer_fold=2, best_params=best_params or {}, val_auc=val_auc)


def test_lr_export_matches_the_fitted_estimator(data, tmp_path):
    pipe = _fit("lr", data)
    clf = pipe.named_steps["clf"]
    arrays = export.estimator_arrays("lr", pipe)
    assert set(arrays) == {"coef_", "intercept_", "classes_", "n_features_in_"}
    np.testing.assert_array_equal(arrays["coef_"], clf.coef_)
    np.testing.assert_array_equal(arrays["intercept_"], clf.intercept_)
    np.testing.assert_array_equal(arrays["classes_"], clf.classes_)
    assert int(arrays["n_features_in_"]) == clf.n_features_in_

    paths = _write(tmp_path, "lr", pipe, best_params={"C": 1.0}, val_auc=0.735)
    assert paths["npz"].is_file() and paths["json"].is_file() and "pt" not in paths
    with np.load(paths["npz"]) as weights:
        assert set(weights.files) == {"coef_", "intercept_", "classes_", "n_features_in_"}
        np.testing.assert_array_equal(weights["coef_"], clf.coef_)
    sidecar = json.loads(paths["json"].read_text())
    assert sidecar["model"] == "lr"
    assert sidecar["seed"] == 3 and sidecar["outer_fold"] == 2
    assert sidecar["best_params"] == {"C": 1.0}
    assert sidecar["val_auc"] == pytest.approx(0.735)
    assert sidecar["exported_keys"] == {"npz": [
        "classes_", "coef_", "intercept_", "n_features_in_"]}
    assert sidecar["n_input_features"] == N_FEATURES
    assert "canonical loadable artifact" in sidecar["note"]


@pytest.mark.parametrize("name", ["rf", "knn", "kmeans"])
def test_tree_neighbour_and_cluster_exports(name, data, tmp_path):
    pipe = _fit(name, data)
    clf = pipe.named_steps["clf"]
    arrays = export.estimator_arrays(name, pipe)
    if name == "rf":
        assert set(arrays) == {
            "feature_importances_", "classes_", "n_features_in_", "n_estimators_"}
        np.testing.assert_array_equal(arrays["feature_importances_"],
                                      clf.feature_importances_)
        # sklearn 1.9 exposes n_estimators as a constructor param only; the export
        # records the number of fitted trees under the documented n_estimators_ key.
        assert int(arrays["n_estimators_"]) == len(clf.estimators_) == clf.n_estimators
        np.testing.assert_array_equal(arrays["classes_"], clf.classes_)
    elif name == "knn":
        assert set(arrays) == {"_fit_X", "_y", "classes_", "n_features_in_"}
        np.testing.assert_array_equal(arrays["_fit_X"], clf._fit_X)
        np.testing.assert_array_equal(arrays["_y"], clf._y)
        np.testing.assert_array_equal(arrays["classes_"], clf.classes_)
    else:
        assert set(arrays) == {
            "km_.cluster_centers_", "km_.labels_", "km_.inertia_", "rate_", "classes_"}
        np.testing.assert_array_equal(arrays["km_.cluster_centers_"],
                                      clf.km_.cluster_centers_)
        np.testing.assert_array_equal(arrays["km_.labels_"], clf.km_.labels_)
        assert float(arrays["km_.inertia_"]) == clf.km_.inertia_
        np.testing.assert_array_equal(arrays["rate_"], clf.rate_)

    paths = _write(tmp_path, name, pipe)
    with np.load(paths["npz"]) as weights:
        for key, value in arrays.items():
            np.testing.assert_array_equal(weights[key], value)
    assert json.loads(paths["json"].read_text())["exported_keys"]["npz"] == sorted(arrays)


def test_svm_exports_prefixed_calibrated_arrays(data, tmp_path):
    pipe = _fit("svm", data)
    calibrated = pipe.named_steps["clf"].calibrated_
    arrays = export.estimator_arrays("svm", pipe)
    assert len(calibrated.calibrated_classifiers_) == 3
    for index, classifier in enumerate(calibrated.calibrated_classifiers_):
        svc = classifier.estimator.named_steps["svc"]
        for attr in ("support_vectors_", "dual_coef_", "intercept_", "n_support_"):
            np.testing.assert_array_equal(arrays[f"cal{index}__svc__{attr}"],
                                          getattr(svc, attr))
        np.testing.assert_array_equal(arrays[f"cal{index}__svc__classes_"], svc.classes_)
        calibrator = classifier.calibrators[0]
        assert arrays[f"cal{index}__calibrator__a_"] == pytest.approx(calibrator.a_)
        assert arrays[f"cal{index}__calibrator__b_"] == pytest.approx(calibrator.b_)
    paths = _write(tmp_path, "svm", pipe)
    with np.load(paths["npz"]) as weights:
        assert set(weights.files) == set(arrays)
        assert "cal0__svc__support_vectors_" in weights.files
        np.testing.assert_array_equal(weights["cal0__svc__support_vectors_"],
                                      arrays["cal0__svc__support_vectors_"])


def test_fnn_pt_round_trip_and_npz_preprocessing(data, tmp_path):
    pipe = _fit("fnn", data)
    clf = pipe.named_steps["clf"]
    paths = _write(tmp_path, "fnn", pipe, best_params={"hidden": [8]}, val_auc=0.69)
    assert paths["pt"].is_file()

    payload = torch.load(paths["pt"], weights_only=True)
    assert set(payload) == {
        "state_dict", "architecture", "training", "n_features", "preprocessing"}
    assert payload["architecture"] == {
        "hidden": [8], "dropout": float(clf.dropout), "lr": float(clf.lr),
        "weight_decay": float(clf.weight_decay)}
    assert payload["training"]["best_epoch_"] == clf.best_epoch_
    assert payload["training"]["best_loss_"] == clf.best_loss_
    assert payload["training"]["early_stopping_"] is clf.early_stopping_
    assert isinstance(payload["n_features"], int)
    assert payload["n_features"] == clf.model_[0].in_features

    # A fresh estimator built from the stored architecture loads the state dict.
    architecture = payload["architecture"]
    fresh = FNNClassifier(hidden=architecture["hidden"], dropout=architecture["dropout"],
                          lr=architecture["lr"],
                          weight_decay=architecture["weight_decay"])
    fresh.model_ = fresh._build(payload["n_features"])
    fresh.model_.load_state_dict(payload["state_dict"])
    fresh.model_.eval()
    for key, value in fresh.model_.state_dict().items():
        torch.testing.assert_close(value, payload["state_dict"][key])
    features = torch.from_numpy(
        clf.pre_.transform(data[0][:6]).astype(np.float32))
    with torch.no_grad():
        torch.testing.assert_close(fresh.model_(features), clf.model_(features))

    # Preprocessing statistics travel with the payload.
    np.testing.assert_allclose(
        payload["preprocessing"]["imputer_statistics"].numpy(),
        clf.pre_.named_steps["imputer"].statistics_)
    np.testing.assert_array_equal(
        payload["preprocessing"]["variance_support"].numpy(),
        clf.pre_.named_steps["var"].get_support())
    np.testing.assert_allclose(
        payload["preprocessing"]["scaler_mean"].numpy(),
        clf.pre_.named_steps["scaler"].mean_.astype(np.float32))
    np.testing.assert_allclose(
        payload["preprocessing"]["scaler_scale"].numpy(),
        clf.pre_.named_steps["scaler"].scale_.astype(np.float32))

    with np.load(paths["npz"]) as weights:
        assert any(key.startswith("state_dict__") for key in weights.files)
        assert "preprocessing__variance_support" in weights.files
        np.testing.assert_array_equal(
            weights["preprocessing__variance_support"],
            clf.pre_.named_steps["var"].get_support())
        for key, tensor in clf.model_.state_dict().items():
            np.testing.assert_array_equal(weights[f"state_dict__{key}"], tensor.numpy())

    sidecar = json.loads(paths["json"].read_text())
    assert sidecar["architecture"] == payload["architecture"]
    assert sidecar["training"]["best_epoch_"] == clf.best_epoch_
    assert sidecar["training"]["early_stopping_"] is clf.early_stopping_
    assert sidecar["n_features"] == payload["n_features"]
    assert sidecar["pt_file"] == paths["pt"].name
    assert set(sidecar["exported_keys"]) == {"npz", "pt"}
    assert len(sidecar["state_dict_keys"]) == len(clf.model_.state_dict())


def test_export_is_defensive_when_attributes_are_missing(tmp_path):
    fake = SimpleNamespace(steps=[("clf", object())])
    assert export.estimator_arrays("lr", fake) == {}
    assert export.estimator_arrays("fnn", fake) == {}
    paths = _write(tmp_path, "lr", fake)
    with np.load(paths["npz"]) as weights:
        assert weights.files == []
    sidecar = json.loads(paths["json"].read_text())
    assert sidecar["exported_keys"] == {"npz": []}

    fnn_paths = _write(tmp_path, "fnn", fake)
    assert "pt" not in fnn_paths
    fnn_sidecar = json.loads(fnn_paths["json"].read_text())
    assert "pt_error" in fnn_sidecar
    assert fnn_sidecar["exported_keys"] == {"npz": []}


def test_bundle_note_and_export_keys_are_json_serialisable(data, tmp_path):
    pipe = _fit("kmeans", data)
    paths = _write(tmp_path, "kmeans", pipe, best_params={"n_clusters": np.int64(3)},
                   val_auc=np.float64(0.6))
    sidecar = json.loads(paths["json"].read_text())
    assert sidecar["best_params"] == {"n_clusters": 3}
    assert sidecar["val_auc"] == pytest.approx(0.6)
    assert isinstance(sidecar["exported_keys"], dict)
