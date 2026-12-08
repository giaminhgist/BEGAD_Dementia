"""Inspectable weight exports written alongside the canonical joblib bundles.

For every model, seed and outer fold this module writes ``weights/<model>_seed<seed>_fold<k>.npz``
(the final estimator's learned numeric arrays) and a ``.json`` sidecar with metadata. The FNN
additionally gets a ``.pt`` file with its ``state_dict``, architecture, training metadata and
preprocessing statistics.

Why a separate module: the export is a pure, defensive read of fitted estimators. Keeping it out
of :mod:`baseline.cv` isolates the only new artifact code from the ported CV logic, and makes the
exporter directly testable without running a fold.

The joblib bundle is the canonical loadable artifact; these files are for inspection and
transfer. Export never raises into the CV loop: attribute lookups are individually guarded and
:func:`baseline.cv.run_model` also wraps the call defensively.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

NOTE = ("The joblib bundle is the canonical loadable artifact; weight files are for "
        "inspection and transfer.")
STATE_DICT_PREFIX = "state_dict__"


def _as_array(value: Any) -> np.ndarray | None:
    """Return a numeric array for ``value``, or None when it is not exportable."""
    try:
        array = np.asarray(value)
    except Exception:
        return None
    if array.dtype == object or array.dtype.kind in {"U", "S", "V"}:
        return None
    return array


def _collect(out: dict[str, np.ndarray], prefix: str, obj: Any, attrs: list[str]) -> None:
    """Copy each present numeric attribute of ``obj`` into ``out`` under ``prefix + attr``."""
    if obj is None:
        return
    for attr in attrs:
        try:
            value = getattr(obj, attr)
        except Exception:
            continue
        if value is None:
            continue
        array = _as_array(value)
        if array is not None:
            out[prefix + attr] = array


def _pipeline_estimator(pipeline: Any) -> Any:
    try:
        return pipeline.named_steps["clf"]
    except Exception:
        return getattr(pipeline, "steps", [])[-1][1] if getattr(pipeline, "steps", None) else None


def _svm_arrays(clf: Any) -> dict[str, np.ndarray]:
    """SVC arrays and Platt parameters, prefixed per calibrated classifier."""
    out: dict[str, np.ndarray] = {}
    calibrated = getattr(clf, "calibrated_", None)
    classifiers = getattr(calibrated, "calibrated_classifiers_", None) or []
    for index, calibrated_classifier in enumerate(classifiers):
        estimator = getattr(calibrated_classifier, "estimator", None)
        if estimator is None:
            estimator = getattr(calibrated_classifier, "base_estimator", None)
        if estimator is not None and hasattr(estimator, "named_steps"):
            svc = estimator.named_steps.get("svc")
        else:
            svc = estimator
        _collect(out, f"cal{index}__svc__", svc,
                 ["support_vectors_", "dual_coef_", "intercept_", "n_support_", "classes_"])
        calibrators = getattr(calibrated_classifier, "calibrators", None) or []
        if calibrators:
            _collect(out, f"cal{index}__calibrator__", calibrators[0], ["a_", "b_"])
    return out


def _fnn_preprocessing(clf: Any) -> tuple[Any, Any, Any]:
    pre = getattr(clf, "pre_", None)
    steps = getattr(pre, "named_steps", {}) if pre is not None else {}
    return steps.get("imputer"), steps.get("var"), steps.get("scaler")


def _fnn_n_features(clf: Any) -> int | None:
    """Effective network input width (after variance filtering), used to rebuild the model."""
    model = getattr(clf, "model_", None)
    try:
        first = model[0]  # nn.Sequential
        n_features = int(first.in_features)
        if n_features > 0:
            return n_features
    except Exception:
        pass
    _, _, scaler = _fnn_preprocessing(clf)
    try:
        return int(np.asarray(scaler.mean_).size)
    except Exception:
        return None


def _fnn_arrays(clf: Any) -> dict[str, np.ndarray]:
    """State-dict and preprocessing arrays as numpy for the shared .npz export."""
    out: dict[str, np.ndarray] = {}
    model = getattr(clf, "model_", None)
    state_dict = getattr(model, "state_dict", None)
    if callable(state_dict):
        try:
            for key, tensor in state_dict().items():
                out[STATE_DICT_PREFIX + key] = tensor.detach().cpu().numpy()
        except Exception:
            pass
    imputer, var, scaler = _fnn_preprocessing(clf)
    _collect(out, "preprocessing__imputer__", imputer, ["statistics_"])
    if var is not None:
        try:
            out["preprocessing__variance_support"] = np.asarray(var.get_support())
        except Exception:
            pass
    _collect(out, "preprocessing__scaler__", scaler, ["mean_", "scale_"])
    _collect(out, "", clf, ["classes_"])
    return out


def estimator_arrays(name: str, pipeline: Any) -> dict[str, np.ndarray]:
    """The learned numeric arrays of one fitted pipeline, by model family."""
    clf = _pipeline_estimator(pipeline)
    out: dict[str, np.ndarray] = {}
    if clf is None:
        return out
    if name == "lr":
        _collect(out, "", clf, ["coef_", "intercept_", "classes_", "n_features_in_"])
    elif name == "svm":
        out.update(_svm_arrays(clf))
    elif name == "rf":
        _collect(out, "", clf, ["feature_importances_", "classes_", "n_features_in_"])
        n_estimators = getattr(clf, "n_estimators_", None)
        if n_estimators is None:
            try:
                n_estimators = len(clf.estimators_)
            except Exception:
                n_estimators = None
        if n_estimators is not None:
            out["n_estimators_"] = np.asarray(int(n_estimators))
    elif name == "knn":
        _collect(out, "", clf, ["_fit_X", "_y", "classes_", "n_features_in_"])
    elif name == "kmeans":
        clusterer = getattr(clf, "km_", None)
        _collect(out, "km_.", clusterer, ["cluster_centers_", "labels_", "inertia_"])
        _collect(out, "", clf, ["rate_", "classes_"])
    elif name == "fnn":
        out.update(_fnn_arrays(clf))
    return out


def _json_value(value: Any) -> Any:
    """Recursively convert numpy/torch/path values into JSON-serialisable objects."""
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return repr(value)


def _fnn_payload(clf: Any) -> dict[str, Any]:
    """The torch payload: state dict, architecture, training metadata and preprocessing."""
    imputer, var, scaler = _fnn_preprocessing(clf)
    state_dict = {key: tensor.detach().cpu().clone()
                  for key, tensor in clf.model_.state_dict().items()}
    preprocessing: dict[str, Any] = {}
    if imputer is not None:
        preprocessing["imputer_statistics"] = torch.as_tensor(
            np.asarray(imputer.statistics_, dtype=np.float32))
    if var is not None:
        preprocessing["variance_support"] = torch.as_tensor(np.asarray(var.get_support()))
    if scaler is not None:
        preprocessing["scaler_mean"] = torch.as_tensor(
            np.asarray(scaler.mean_, dtype=np.float32))
        preprocessing["scaler_scale"] = torch.as_tensor(
            np.asarray(scaler.scale_, dtype=np.float32))
    return {
        "state_dict": state_dict,
        "architecture": {
            "hidden": [int(h) for h in clf.hidden],
            "dropout": float(clf.dropout),
            "lr": float(clf.lr),
            "weight_decay": float(clf.weight_decay),
        },
        "training": {
            "best_epoch_": clf.best_epoch_,
            "best_loss_": clf.best_loss_,
            "early_stopping_": bool(clf.early_stopping_),
            "max_epochs": int(clf.max_epochs),
            "patience": int(clf.patience),
            "batch_size": int(clf.batch_size),
            "val_frac": float(clf.val_frac),
            "fixed_epochs": int(clf.fixed_epochs),
            "random_state": int(clf.random_state or 0),
        },
        "n_features": _fnn_n_features(clf),
        "preprocessing": preprocessing,
    }


def _fnn_training_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "architecture": payload["architecture"],
        "training": payload["training"],
        "n_features": payload["n_features"],
    }


def export_fold_weights(name: str, pipeline: Any, feature_names: list[str], out_dir: str | Path,
                        seed: int, outer_fold: int, best_params: dict[str, Any],
                        val_auc: float) -> dict[str, Any]:
    """Write the ``.npz``/``.pt`` weights and the ``.json`` sidecar for one fitted fold."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_seed{seed}_fold{outer_fold}"
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}.json"

    arrays = estimator_arrays(name, pipeline)
    np.savez_compressed(npz_path, **arrays)
    exported: dict[str, Any] = {"npz": sorted(arrays)}

    sidecar: dict[str, Any] = {
        "model": name,
        "seed": int(seed),
        "outer_fold": int(outer_fold),
        "best_params": _json_value(best_params),
        "val_auc": float(val_auc),
        "files": [npz_path.name, json_path.name],
        "note": NOTE,
        "n_input_features": int(len(feature_names)),
    }
    if name == "fnn":
        pt_path = out_dir / f"{stem}.pt"
        try:
            payload = _fnn_payload(_pipeline_estimator(pipeline))
        except Exception as exc:  # defensive: a malformed estimator must not stop export
            sidecar["pt_error"] = f"{type(exc).__name__}: {exc}"
        else:
            torch.save(payload, pt_path)
            exported["pt"] = sorted(payload)
            sidecar["files"].append(pt_path.name)
            sidecar["pt_file"] = pt_path.name
            sidecar["pt_keys"] = sorted(payload)
            sidecar["state_dict_keys"] = sorted(payload["state_dict"])
            sidecar.update(_fnn_training_metadata(payload))
    sidecar["exported_keys"] = exported
    json_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    result: dict[str, Any] = {"npz": npz_path, "json": json_path, "keys": sorted(arrays)}
    pt_path = out_dir / f"{stem}.pt"
    if name == "fnn" and pt_path.is_file():
        result["pt"] = pt_path
    return result
