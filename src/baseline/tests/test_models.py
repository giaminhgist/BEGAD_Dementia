"""Tests for the model registry, the sklearn wrapper classifiers and the FNN."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from baseline import models
from baseline.data import load_config
from baseline.fnn import FNNClassifier, grouped_holdout

MODEL_ALLOWLIST = tuple(models.BUILDERS)
N_SUBJECTS = 48
SESSIONS_PER_SUBJECT = 2

# Small, fast settings for the shared synthetic data; kept separate from the shipped config.
MODEL_PARAMS = {
    "lr": {"solver": "liblinear", "class_weight": "balanced", "max_iter": 2000},
    "svm": {"class_weight": "balanced", "calib_folds": 4},
    "rf": {"n_estimators": 12, "n_jobs": 1},
    "knn": {"n_neighbors": 3},
    "kmeans": {"n_clusters": 3},
    "fnn": {"hidden": [8], "max_epochs": 8, "patience": 3, "fixed_epochs": 3, "batch_size": 16},
}

EXPECTED_STEPS = {
    "lr": ["imputer", "var", "scaler", "clf"],
    "svm": ["clf"],
    "rf": ["imputer", "var", "clf"],
    "knn": ["imputer", "var", "scaler", "clf"],
    "kmeans": ["imputer", "var", "scaler", "clf"],
    "fnn": ["clf"],
}


@pytest.fixture(scope="module")
def data():
    """Imbalanced subject-grouped data with NaNs and one constant column."""
    rng = np.random.default_rng(20261204)
    subjects = np.repeat(np.arange(N_SUBJECTS), SESSIONS_PER_SUBJECT)
    # 36 CN subjects and 12 MCI subjects; every subject has two sessions.
    y = np.repeat(np.array([0] * 36 + [1] * 12), SESSIONS_PER_SUBJECT)
    X = rng.normal(size=(len(y), 6))
    X[:, 0] += 1.4 * y
    X[:, 1] -= 0.9 * y
    X[:, 2] = 5.0
    X[::11, 0] = np.nan
    X[1::13, 1] = np.nan
    return X, y, subjects


def _assert_same_values(actual, expected) -> None:
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)  # NaN-aware


def _fnn_holdout_loss(clf, X, y) -> float:
    """Validation loss of the fitted (restored) model on its grouped holdout."""
    y = np.asarray(y)
    train_idx = clf.train_idx_
    n_pos = int(y[train_idx].sum())
    n_neg = len(train_idx) - n_pos
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))
    X_holdout = torch.from_numpy(clf.pre_.transform(X[clf.holdout_idx_]).astype(np.float32))
    y_holdout = torch.from_numpy(y[clf.holdout_idx_].astype(np.float32))
    with torch.no_grad():
        return loss_fn(clf.model_(X_holdout).squeeze(1), y_holdout).item()


def test_synthetic_data_has_required_properties(data):
    X, y, groups = data
    assert len(np.unique(groups)) == N_SUBJECTS
    assert 0 < y.mean() < 0.5
    assert np.isnan(X).any()
    assert np.unique(X[:, 2]).size == 1
    assert len(np.unique(y)) == 2


def test_registry_builds_pipelines_for_all_models():
    assert set(models.BUILDERS) == {"lr", "svm", "rf", "knn", "kmeans", "fnn"}
    assert models.GROUP_AWARE == {"svm", "fnn"}
    for name in MODEL_ALLOWLIST:
        pipe = models.build(name, 0, MODEL_PARAMS[name])
        assert isinstance(pipe, Pipeline)
        assert pipe.steps[-1][0] == "clf"
    with pytest.raises(KeyError):
        models.build("not_a_model", 0)


@pytest.mark.parametrize("name", MODEL_ALLOWLIST)
def test_pipeline_step_names(name):
    pipe = models.build(name, 0, MODEL_PARAMS[name])
    assert [step for step, _ in pipe.steps] == EXPECTED_STEPS[name]


def test_rf_is_the_only_builder_without_scaler(data):
    X, y, groups = data
    for name in MODEL_ALLOWLIST:
        pipe = models.build(name, 0, MODEL_PARAMS[name])
        if name in models.GROUP_AWARE:
            pipe.fit(X, y, clf__groups=groups)
        else:
            pipe.fit(X, y)
        if name == "svm":
            steps = pipe.named_steps["clf"]._base().named_steps
        elif name == "fnn":
            steps = pipe.named_steps["clf"].pre_.named_steps
        else:
            steps = pipe.named_steps
        assert ("scaler" in steps) is (name != "rf")


def test_svm_preprocessing_lives_inside_the_calibrated_estimator():
    pipe = models.build("svm", 0, {})
    assert [step for step, _ in pipe.steps] == ["clf"]
    base = pipe.named_steps["clf"]._base()
    assert [step for step, _ in base.steps] == ["imputer", "var", "scaler", "svc"]


def test_preprocessing_is_fitted_on_train_only():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(40, 3))
    X_train[0, 0] = np.nan
    X_test = rng.normal(loc=100.0, size=(10, 3))
    X_test[0, 1] = np.nan
    y = rng.integers(0, 2, 40)
    pipe = models.build("lr", 0, {"solver": "liblinear"}).fit(X_train, y)
    np.testing.assert_allclose(pipe.named_steps["imputer"].statistics_,
                               np.nanmedian(X_train, axis=0))
    np.testing.assert_allclose(
        pipe.named_steps["scaler"].mean_,
        pipe.named_steps["imputer"].transform(X_train).mean(axis=0))
    transformed_test = pipe.named_steps["imputer"].transform(X_test)
    assert transformed_test[0, 1] == np.nanmedian(X_train[:, 1])


def test_prefix_and_shrink_grid():
    grid = {"C": [0.1, 1.0], "l1_ratio": [0.0, 1.0]}
    expected = {"clf__C": [0.1, 1.0], "clf__l1_ratio": [0.0, 1.0]}
    assert models.prefix_grid(grid) == expected
    assert models.prefix_grid([grid]) == [expected]
    assert models.prefix_grid({}) == {}
    assert models.shrink_grid(grid) == {"C": [0.1], "l1_ratio": [0.0]}
    assert models.shrink_grid([grid]) == {"C": [0.1], "l1_ratio": [0.0]}
    assert models.shrink_grid({}) == {}


def test_shrink_grid_keeps_nested_architecture_values():
    grid = {"hidden": [[16], [32, 16]]}
    shrunk = models.shrink_grid(grid)
    assert shrunk == {"hidden": [[16]]}
    assert list(ParameterGrid(models.prefix_grid(shrunk))) == [{"clf__hidden": [16]}]


@pytest.mark.parametrize("name", MODEL_ALLOWLIST)
def test_each_model_fits_and_predicts(data, name):
    X, y, groups = data
    pipe = models.build(name, 0, MODEL_PARAMS[name])
    if name in models.GROUP_AWARE:
        pipe.fit(X, y, clf__groups=groups)
    else:
        pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    predictions = pipe.predict(X)
    assert predictions.shape == (len(y),)
    assert set(np.unique(predictions)) <= {0, 1}


@pytest.mark.parametrize("l1_ratio", [0.0, 1.0])
def test_lr_l1_ratio_fits_without_penalty_warnings(data, l1_ratio):
    X, y, _ = data
    params = {**MODEL_PARAMS["lr"], "l1_ratio": l1_ratio}
    pipe = models.build("lr", 0, params)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        pipe.fit(X, y)
    offending = [w for w in recorded
                 if issubclass(w.category, FutureWarning) or "penalty" in str(w.message).lower()]
    assert offending == []
    assert np.isfinite(pipe.predict_proba(X)).all()


def test_kmeans_probabilities_are_smoothed_cluster_rates(data):
    X, y, _ = data
    alpha = 0.7
    pipe = models.build("kmeans", 0, {"n_clusters": 3, "alpha": alpha}).fit(X, y)
    clf = pipe.named_steps["clf"]
    labels = clf.km_.labels_
    expected_rate = np.array([
        ((y[labels == c] == 1).sum() + alpha) / ((labels == c).sum() + 2 * alpha)
        for c in range(clf.km_.n_clusters)
    ])
    np.testing.assert_allclose(clf.rate_, expected_rate)
    proba = pipe.predict_proba(X)[:, 1]
    np.testing.assert_allclose(proba, expected_rate[labels])
    assert len(np.unique(np.round(proba, 12))) <= clf.km_.n_clusters
    np.testing.assert_array_equal(pipe.predict(X), (proba >= 0.5).astype(int))


def test_kmeans_requires_positive_alpha_and_caps_k():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    y = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="alpha"):
        models.KMeansClassifier(alpha=0.0).fit(X, y)
    clf = models.KMeansClassifier(n_clusters=50, random_state=0).fit(X, y)
    assert clf.km_.n_clusters == 6
    proba = clf.predict_proba(X)
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_svm_is_group_calibrated_and_has_no_decision_function(data, monkeypatch):
    X, y, groups = data
    seen = {}
    original_fit = CalibratedClassifierCV.fit

    def spy(self, X, y, **kwargs):
        seen["cv"] = list(self.cv) if not isinstance(self.cv, str) else self.cv
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(CalibratedClassifierCV, "fit", spy)
    pipe = models.build("svm", 0, {"class_weight": "balanced", "calib_folds": 4})
    clf = pipe.named_steps["clf"]
    assert isinstance(clf, models.GroupCalibratedSVM)
    assert not hasattr(clf, "decision_function")
    pipe.fit(X, y, clf__groups=groups)

    assert len(seen["cv"]) == 4
    for train_idx, test_idx in seen["cv"]:
        assert not set(groups[train_idx]) & set(groups[test_idx])
        assert set(np.unique(y[train_idx])) == {0, 1}
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_svm_calibration_folds_are_capped_by_subjects_per_class(monkeypatch):
    rng = np.random.default_rng(3)
    subjects = np.repeat(np.arange(12), 2)
    y = np.repeat(np.array([0] * 9 + [1] * 3), 2)
    X = rng.normal(size=(len(y), 4))
    X[:, 0] += 1.5 * y
    seen = {}
    original_fit = CalibratedClassifierCV.fit

    def spy(self, X, y, **kwargs):
        seen["cv"] = list(self.cv) if not isinstance(self.cv, str) else self.cv
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(CalibratedClassifierCV, "fit", spy)
    clf = models.GroupCalibratedSVM(calib_folds=4, random_state=0).fit(X, y, groups=subjects)

    assert len(seen["cv"]) == 3  # capped by the three MCI subjects
    for train_idx, test_idx in seen["cv"]:
        assert not set(subjects[train_idx]) & set(subjects[test_idx])
    assert isinstance(clf.calibrated_, CalibratedClassifierCV)
    assert clf.calibrated_.get_params()["method"] == "sigmoid"
    assert clf.calibrated_.get_params()["ensemble"] is True
    assert len(clf.calibrated_.calibrated_classifiers_) == 3


def test_svm_builder_rejects_probability_param():
    with pytest.raises(TypeError, match="probability"):
        models.build("svm", 0, {"probability": True})


def test_svm_warns_when_groups_are_missing():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    with pytest.warns(UserWarning, match="without groups"):
        models.GroupCalibratedSVM(random_state=0, calib_folds=2).fit(X, y)


def test_fnn_same_seed_is_deterministic_and_holdout_is_grouped(data):
    X, y, groups = data
    params = {"hidden": [8], "max_epochs": 10, "patience": 3, "batch_size": 16}
    a = FNNClassifier(random_state=7, **params).fit(X, y, groups=groups)
    b = FNNClassifier(random_state=7, **params).fit(X, y, groups=groups)

    assert a.early_stopping_ and b.early_stopping_
    train_idx, holdout_idx = a.train_idx_, a.holdout_idx_
    assert len(holdout_idx) > 0
    assert not set(groups[train_idx]) & set(groups[holdout_idx])
    np.testing.assert_allclose(a.pre_.named_steps["imputer"].statistics_,
                               np.nanmedian(X[train_idx], axis=0))
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
    assert np.isfinite(a.predict_proba(X)).all()


def test_fnn_fixed_epoch_fallback_with_one_subject(data, monkeypatch):
    X, y, _ = data
    steps = []
    original_step = torch.optim.AdamW.step

    def spy_step(self, closure=None):
        steps.append(1)
        return original_step(self, closure=closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy_step)
    groups = np.zeros(len(y), dtype=int)
    batch_size, fixed_epochs = 16, 3
    clf = FNNClassifier(hidden=[4], fixed_epochs=fixed_epochs, batch_size=batch_size,
                        random_state=0)
    clf.fit(X, y, groups=groups)

    assert not clf.early_stopping_
    assert clf.holdout_idx_ is None
    assert clf.val_losses_ == []
    assert clf.best_epoch_ is None and clf.best_loss_ is None
    assert grouped_holdout(y, None, 0.2, 0) is None
    assert len(steps) == fixed_epochs * math.ceil(len(y) / batch_size) == 18
    proba = clf.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
    assert set(np.unique(clf.predict(X))) <= {0, 1}


def test_fnn_uses_adamw_with_grouped_imbalance_pos_weight(data, monkeypatch):
    X, y, groups = data
    optimizers = []
    original_adamw_init = torch.optim.AdamW.__init__

    def spy_adamw_init(self, params, **kwargs):
        optimizers.append(dict(kwargs))
        original_adamw_init(self, params, **kwargs)

    pos_weights = []
    original_loss_init = torch.nn.BCEWithLogitsLoss.__init__

    def spy_loss_init(self, *args, **kwargs):
        pos_weights.append(kwargs.get("pos_weight"))
        original_loss_init(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "__init__", spy_adamw_init)
    monkeypatch.setattr(torch.nn.BCEWithLogitsLoss, "__init__", spy_loss_init)
    clf = FNNClassifier(hidden=[8], max_epochs=8, patience=3, batch_size=16,
                        lr=0.005, weight_decay=0.01, random_state=7).fit(X, y, groups=groups)

    assert clf.early_stopping_
    assert torch.get_num_threads() == 1
    assert len(optimizers) == 1
    assert optimizers[0]["lr"] == pytest.approx(0.005)
    assert optimizers[0]["weight_decay"] == pytest.approx(0.01)
    train_idx = clf.train_idx_
    n_pos = int(y[train_idx].sum())
    n_neg = len(train_idx) - n_pos
    all_ratio = (len(y) - int(y.sum())) / int(y.sum())
    assert len(pos_weights) == 1
    assert float(pos_weights[0]) == pytest.approx(n_neg / n_pos)
    assert float(pos_weights[0]) > 1.0
    assert not math.isclose(n_neg / n_pos, all_ratio)  # holdout subset, not all rows
    assert clf.predict_proba(X).shape == (len(y), 2)


def test_fnn_restores_the_best_validation_epoch(data):
    X, y, groups = data
    # This deterministic configuration has a non-monotonic validation curve: the best epoch
    # (3) is well before the last epoch (5), so restoring the last model would be visibly worse.
    clf = FNNClassifier(hidden=[16, 8], dropout=0.2, lr=0.1, max_epochs=20, patience=2,
                        batch_size=16, random_state=1).fit(X, y, groups=groups)

    losses = clf.val_losses_
    assert clf.early_stopping_
    assert len(losses) >= 2
    assert clf.best_epoch_ < len(losses) - 1
    assert clf.best_loss_ == pytest.approx(min(losses), abs=1e-6)
    restored = _fnn_holdout_loss(clf, X, y)
    assert restored == pytest.approx(clf.best_loss_, abs=1e-6)
    assert restored == pytest.approx(min(losses), abs=1e-6)
    assert restored < losses[-1] - 1e-4  # the last epoch was worse; the rollback matters


def test_fnn_batch_size_one_fits_and_predicts():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 3))
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0])
    clf = FNNClassifier(hidden=[4], fixed_epochs=1, batch_size=1, random_state=0).fit(X, y)
    assert clf.predict_proba(X).shape == (9, 2)
    assert np.isfinite(clf.predict_proba(X)).all()
    assert clf.predict(X).shape == (9,)


@pytest.mark.parametrize(
    ("name", "params", "grid", "target"),
    [
        ("svm", {"class_weight": "balanced", "calib_folds": 4},
         {"clf__C": [0.1, 1.0]}, models.GroupCalibratedSVM),
        ("fnn", {"hidden": [4], "max_epochs": 5, "patience": 2, "fixed_epochs": 2,
                 "batch_size": 16}, {"clf__hidden": [[4], [8]]}, FNNClassifier),
    ],
    ids=["svm", "fnn"],
)
def test_grouped_grid_search_smoke(data, monkeypatch, name, params, grid, target):
    X, y, groups = data
    received = []
    original_fit = target.fit

    def spy(self, X_fit, y_fit, groups=None):
        assert groups is not None
        received.append((np.array(X_fit, dtype=float, copy=True), np.asarray(groups).copy()))
        return original_fit(self, X_fit, y_fit, groups=groups)

    monkeypatch.setattr(target, "fit", spy)
    splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, groups))
    expected = [(X[train_idx].copy(), groups[train_idx].copy()) for train_idx, _ in splits]
    search = GridSearchCV(models.build(name, 0, params), grid, scoring="roc_auc",
                          cv=splits, refit=False, n_jobs=1)
    search.fit(X, y, clf__groups=groups)

    n_candidates = int(np.prod([len(values) for values in grid.values()]))
    assert len(search.cv_results_["mean_test_score"]) == n_candidates
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    # GridSearchCV slices clf__groups per train fold; rows and groups both arrive aligned.
    assert len(received) == n_candidates * len(splits)
    for i, (got_X, got_groups) in enumerate(received):
        expected_X, expected_groups = expected[i % len(splits)]
        _assert_same_values(got_X, expected_X)
        _assert_same_values(got_groups, expected_groups)


def test_fnn_zero_weight_decay_fits(data):
    X, y, groups = data
    clf = FNNClassifier(hidden=[4], dropout=0.0, weight_decay=0.0, lr=1e-3,
                        max_epochs=2, patience=1, batch_size=1, val_frac=0.5,
                        fixed_epochs=1, random_state=0)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        clf.fit(X, y, groups=groups)
        proba = clf.predict_proba(X)
    assert recorded == []
    assert proba.shape == (len(y), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


def test_fnn_tiny_val_frac_falls_back_without_overflow(data):
    X, y, groups = data
    assert grouped_holdout(y, groups, 1e-310, 0) is None
    clf = FNNClassifier(hidden=[4], val_frac=1e-310, fixed_epochs=2, batch_size=16,
                        random_state=0)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        clf.fit(X, y, groups=groups)
    assert recorded == []
    assert not clf.early_stopping_
    assert clf.holdout_idx_ is None
    assert clf.val_losses_ == []
    assert clf.predict_proba(X).shape == (len(y), 2)


def test_all_shipped_grid_candidates_fit(data):
    cfg = load_config()
    X, y, groups = data
    counts = {}
    for name in MODEL_ALLOWLIST:
        block = cfg["models"][name]
        fixed = dict(block.get("params", {}))
        grid = block.get("grid", {})
        specs = grid if isinstance(grid, list) else [grid]
        n_candidates = 0
        for spec in specs:
            for candidate in ParameterGrid(spec):
                merged = {**fixed, **candidate}
                params = dict(merged)
                if name == "fnn":
                    # Every shipped grid value is exercised; epochs are bounded for test speed.
                    params.update(max_epochs=3, patience=2, fixed_epochs=2, batch_size=16)
                pipe = models.build(name, 0, params)
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    if name in models.GROUP_AWARE:
                        pipe.fit(X, y, clf__groups=groups)
                    else:
                        pipe.fit(X, y)
                    proba = pipe.predict_proba(X)
                offending = [f"{w.category.__name__}: {w.message}" for w in recorded]
                assert offending == [], f"{name} {candidate}: {offending}"
                assert proba.shape == (len(y), 2)
                assert np.isfinite(proba).all()
                n_candidates += 1
        counts[name] = n_candidates
    assert counts == {"lr": 8, "svm": 12, "rf": 4, "knn": 10, "kmeans": 5, "fnn": 8}
