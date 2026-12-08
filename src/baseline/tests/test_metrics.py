"""Tests for baseline.metrics: Youden thresholds, per-seed metrics and bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

from baseline.metrics import (
    BOOT_METHOD,
    CI_PERCENTILES,
    ALL_METRICS,
    METRICS,
    _classification_metrics,
    _draw_metric,
    bootstrap_seed_mean_ci,
    constrained_youden_threshold,
    draws_from_predictions,
    make_bootstrap_draws,
    per_seed_metrics,
    threshold_stats,
    youden_threshold,
)


def _roc_youden(y_true, prob) -> float:
    """Reference threshold from sklearn's default ROC curve (pruned, inf first)."""
    fpr, tpr, thresholds = roc_curve(y_true, prob)
    chosen = thresholds[np.argmax(tpr - fpr)]
    if not np.isfinite(chosen):
        return float(np.nextafter(np.max(prob), np.inf))
    return float(chosen)


def _brute_force_youden(y_true, prob) -> float:
    """Independent all-unique max-J oracle: exact numerator, higher threshold on ties."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    if len(p) == 0:
        raise ValueError("at least one sample is required")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float(np.nextafter(np.max(p), np.inf))
    best_numerator = -np.inf
    best_threshold = np.nan
    for threshold in np.unique(p)[::-1]:
        y_pred = p >= threshold
        tp = int((y_pred & (y == 1)).sum())
        fp = int((y_pred & (y == 0)).sum())
        numerator = tp * n_neg - fp * n_pos
        if numerator > best_numerator:
            best_numerator = numerator
            best_threshold = threshold
    if best_numerator <= 0:
        return float(np.nextafter(np.max(p), np.inf))
    return float(best_threshold)


def _exact_j_numerator(y_true, prob, threshold) -> int:
    """Exact J * n_pos * n_neg for one threshold."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    y_pred = p >= threshold
    tp = int((y_pred & (y == 1)).sum())
    fp = int((y_pred & (y == 0)).sum())
    return tp * n_neg - fp * n_pos


def _reference_counts(subjects, ever_mci, n_boot: int, seed: int) -> np.ndarray:
    """Independently rebuild the reference subject-cluster stratified draws."""
    subjects = np.asarray(subjects).astype(str)
    ever = np.asarray(ever_mci, dtype=bool)
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, len(subjects)), dtype=np.int16)
    for stratum in (np.flatnonzero(~ever), np.flatnonzero(ever)):
        if len(stratum) == 0:
            continue
        pick = rng.integers(0, len(stratum), (n_boot, len(stratum)))
        for b in range(n_boot):
            counts[b, stratum] = np.bincount(pick[b], minlength=len(stratum))
    return counts


def _boundary_data():
    """10 positives / 10 negatives where threshold 0.3 gives exactly Sen=0.7, Spec=0.3."""
    positives = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1])
    negatives = np.array([0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.33, 0.28, 0.22, 0.15])
    y = np.concatenate([np.zeros(10, dtype=int), np.ones(10, dtype=int)])
    return y, np.concatenate([negatives, positives])


def _tiny_draws(counts) -> dict:
    return {
        "subjects": np.array(["A", "B"]),
        "ever_mci": np.array([True, False]),
        "counts": np.asarray(counts, dtype=np.int16),
        "rng_seed": 0,
    }


def test_youden_threshold_hand_case_breaks_j_ties_to_higher_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    # J: 0.1 -> 0; 0.35 -> 0.5; 0.4 -> 0.0; 0.8 -> 0.5. The higher threshold wins.
    assert youden_threshold(y, p) == 0.8
    assert _brute_force_youden(y, p) == 0.8


def test_youden_threshold_exact_j_ties_prefer_higher_threshold_5v5():
    # 5 positives / 5 negatives. Thresholds 0.9, 0.8 and 0.7 all have exact numerator 5
    # (J = 1/5); exact integer ranking plus the higher-threshold tie rule returns 0.9.
    # Floating-point subtraction alone is unstable across the three
    # (2/5 - 1/5 = 0.20000000000000004 vs 3/5 - 2/5 = 0.19999999999999996).
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.8, 0.7, 0.6, 0.5, 0.4, 0.9, 0.8, 0.7, 0.5, 0.4])
    assert _exact_j_numerator(y, p, 0.9) == 5
    assert _exact_j_numerator(y, p, 0.8) == 5
    assert _exact_j_numerator(y, p, 0.7) == 5
    assert youden_threshold(y, p) == 0.9
    assert _brute_force_youden(y, p) == 0.9


@pytest.mark.parametrize("case", [0, 1, 2])
def test_youden_threshold_matches_roc_curve_on_continuous_scores(case):
    rng = np.random.default_rng(case)
    y = rng.permutation(np.tile([0, 1], 40))
    p = rng.random(80)  # continuous: no ties, so pruning cannot change the result
    assert len(np.unique(p)) == len(p)
    assert youden_threshold(y, p) == _roc_youden(y, p)


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_youden_threshold_matches_all_unique_brute_force(case):
    rng = np.random.default_rng(100 + case)
    y = rng.permutation(np.tile([0, 1], 40))
    p = np.round(rng.random(80), int(rng.integers(1, 3)))  # deliberate ties
    assert youden_threshold(y, p) == _brute_force_youden(y, p)


def test_youden_threshold_tied_probabilities_use_all_unique_candidates():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.2, 0.2, 0.6, 0.6, 0.9])
    # J: 0.2 -> 0; 0.6 -> 1/6; 0.9 -> 1/3. All-unique scanning keeps 0.9.
    assert youden_threshold(y, p) == 0.9
    assert youden_threshold(y, p) == _brute_force_youden(y, p)


def test_youden_higher_threshold_tie_matches_roc_curve():
    """Tie-order regression: the higher-threshold rule matches roc_curve here.

    Negatives: 0.5, 0.7. Positives: 0.7, 0.8. Exact J = 0.5 at both 0.7 and 0.8.
    sklearn's descending roc_curve argmax returns 0.8; the approved all-unique rule now
    also returns 0.8 because it prefers the higher tied threshold.
    """
    y = np.array([0, 0, 1, 1])
    p = np.array([0.5, 0.7, 0.8, 0.7])
    assert _roc_youden(y, p) == 0.8
    assert youden_threshold(y, p) == 0.8
    assert _brute_force_youden(y, p) == 0.8


def test_youden_threshold_degenerate_all_negative_prediction():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.1, 0.5, 0.6, 0.7])
    # Best J is the "predict nobody positive" point at threshold inf.
    assert youden_threshold(y, p) == np.nextafter(0.7, np.inf)


def test_youden_threshold_all_tied_probabilities_is_degenerate():
    y = np.array([0, 0, 1, 1])
    p = np.full(4, 0.5)
    assert youden_threshold(y, p) == np.nextafter(0.5, np.inf)


def test_youden_threshold_one_class_uses_degenerate_fallback():
    assert youden_threshold([1, 1, 1], [0.1, 0.2, 0.3]) == np.nextafter(0.3, np.inf)
    assert youden_threshold([0, 0, 0], [0.1, 0.2, 0.3]) == np.nextafter(0.3, np.inf)


def test_youden_threshold_empty_input_raises():
    with pytest.raises(ValueError, match="at least one"):
        youden_threshold([], [])


def test_constrained_threshold_accepts_exact_floor_boundary():
    y, p = _boundary_data()
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.7, spec_min=0.3)
    assert feasible is True
    assert threshold == 0.3  # predicted positive when prob >= threshold: 7/10 and 3/10
    sen, spec, j = threshold_stats(y, p, threshold)
    assert sen == 0.7
    assert spec == 0.3
    assert j == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "sen_min, spec_min",
    [
        (float(np.nextafter(0.7, np.inf)), 0.3),
        (0.7, float(np.nextafter(0.3, np.inf))),
    ],
)
def test_constrained_threshold_floor_above_boundary_is_infeasible(sen_min, spec_min):
    y, p = _boundary_data()
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=sen_min, spec_min=spec_min)
    assert feasible is False
    assert threshold == youden_threshold(y, p)


def test_constrained_threshold_breaks_j_ties_by_specificity():
    y = np.concatenate([np.zeros(10, dtype=int), np.ones(10, dtype=int)])
    p = np.array(
        [
            0.85, 0.75, 0.70, 0.60, 0.45, 0.35, 0.30, 0.20, 0.10, 0.05,  # negatives
            0.90, 0.80, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.30, 0.20,  # positives
        ]
    )
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.7, spec_min=0.3)
    assert feasible is True
    assert threshold == 0.5
    sen, spec, _ = threshold_stats(y, p, 0.5)
    sen_lower, spec_lower, _ = threshold_stats(y, p, 0.45)
    assert (sen, spec) == (pytest.approx(0.7), pytest.approx(0.6))
    assert (sen_lower, spec_lower) == (pytest.approx(0.8), pytest.approx(0.5))
    # Same J at 0.5 and 0.45; the higher-specificity threshold wins.
    assert sen + spec == pytest.approx(sen_lower + spec_lower)


def test_constrained_threshold_uses_decimal_floor_not_binary_float():
    # At threshold 0.9: one positive and one negative at 0.9, so Sen=0.1, Spec=0.9, J=0.
    # Threshold 0.5 also gives J=0 (Sen=0.5, Spec=0.5); the higher specificity wins.
    # Fraction(str(0.1)) makes the exact 1/10 boundary feasible; Fraction(0.1) (the binary
    # approximation, slightly above 1/10) would reject 0.9 and return 0.5 instead.
    positives = np.array([0.9, 0.55, 0.52, 0.51, 0.5, 0.45, 0.4, 0.3, 0.2, 0.1])
    negatives = np.array([0.9, 0.85, 0.8, 0.7, 0.6, 0.49, 0.48, 0.4, 0.3, 0.2])
    y = np.concatenate([np.zeros(10, dtype=int), np.ones(10, dtype=int)])
    p = np.concatenate([negatives, positives])
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.1, spec_min=0.5)
    assert feasible is True
    assert threshold == 0.9
    sen, spec, _ = threshold_stats(y, p, 0.9)
    assert sen == pytest.approx(0.1)
    assert spec == pytest.approx(0.9)


@pytest.mark.parametrize(
    "y_true, prob",
    [
        ([1, 1, 1], [0.4, 0.2, 0.9]),
        ([0, 0, 0], [0.4, 0.2, 0.9]),
    ],
)
def test_constrained_threshold_one_class_returns_min_probability(y_true, prob):
    threshold, feasible = constrained_youden_threshold(y_true, prob, sen_min=0.7, spec_min=0.3)
    assert feasible is False
    assert threshold == np.min(prob)


def test_constrained_threshold_empty_input():
    threshold, feasible = constrained_youden_threshold([], [], sen_min=0.7, spec_min=0.3)
    assert np.isnan(threshold)
    assert feasible is False


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_constrained_threshold_drops_nonfinite_probabilities(bad):
    y = np.array([0, 1, 1])
    p = np.array([0.1, bad, 0.9])
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.7, spec_min=0.3)
    assert feasible is True
    assert threshold == 0.9


def test_constrained_threshold_ignores_labels_of_dropped_rows():
    # The rows at prob=nan are dropped before label validation, so the 9.0 label is ignored.
    y = np.array([0.0, 9.0, 1.0])
    p = np.array([0.1, np.nan, 0.9])
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.7, spec_min=0.3)
    assert (threshold, feasible) == (0.9, True)


def test_threshold_stats_hand_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert threshold_stats(y, p, 0.8) == pytest.approx((0.5, 1.0, 0.5))
    assert threshold_stats(y, p, 0.4) == pytest.approx((0.5, 0.5, 0.0))


def test_threshold_stats_missing_class_is_nan():
    sen, spec, j = threshold_stats([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert np.isnan(sen)
    assert spec == 1.0
    assert np.isnan(j)

    sen, spec, j = threshold_stats([1, 1, 1], [0.1, 0.2, 0.3], 0.1)
    assert sen == 1.0
    assert np.isnan(spec)
    assert np.isnan(j)


def test_threshold_stats_empty_input():
    assert np.isnan(threshold_stats([], [], 0.5)).all()


def test_per_seed_metrics_separates_threshold_variants():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8, 0.2])
    y_pred = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    seeds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    variants = np.array(
        ["youden", "youden", "constrained", "constrained",
         "youden", "youden", "constrained", "constrained"]
    )
    out = per_seed_metrics(y, p, y_pred, seeds, variants=variants)
    assert set(out) == {
        (0, "youden"),
        (0, "constrained"),
        (1, "youden"),
        (1, "constrained"),
    }
    assert out[(0, "youden")]["acc"] == 1.0
    assert out[(0, "constrained")]["acc"] == pytest.approx(0.5)
    assert out[(1, "youden")]["acc"] == 0.0
    assert out[(1, "constrained")]["acc"] == pytest.approx(0.5)


def test_per_seed_metrics_does_not_fabricate_absent_pairs():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.8, 0.8, 0.2])
    y_pred = np.array([0, 1, 1, 0])
    seeds = np.array([0, 0, 1, 1])
    variants = np.array(["a", "a", "b", "b"])
    out = per_seed_metrics(y, p, y_pred, seeds, variants=variants)
    assert set(out) == {(0, "a"), (1, "b")}
    assert all(np.isfinite(list(metrics.values())).all() for metrics in out.values())


def test_make_bootstrap_draws_matches_reference_construction():
    subjects = np.array([f"S{i:02d}" for i in range(12)])
    ever = np.array([False] * 7 + [True] * 5)
    draws = make_bootstrap_draws(subjects, ever, n_boot=50, seed=123)

    assert draws["rng_seed"] == 123
    np.testing.assert_array_equal(draws["subjects"], subjects.astype(str))
    np.testing.assert_array_equal(draws["ever_mci"], ever)
    np.testing.assert_array_equal(draws["counts"], _reference_counts(subjects, ever, 50, 123))
    assert draws["counts"].shape == (50, 12)
    assert draws["counts"].dtype == np.int16
    assert np.all(draws["counts"] >= 0)
    # Stratified: each replicate draws exactly the stratum sizes.
    assert np.all(draws["counts"][:, ~ever].sum(axis=1) == 7)
    assert np.all(draws["counts"][:, ever].sum(axis=1) == 5)


def test_make_bootstrap_draws_golden_counts():
    draws = make_bootstrap_draws(
        ["A", "B", "C", "D"], [False, False, True, True], n_boot=2, seed=0)
    expected = np.array([[0, 2, 2, 0], [1, 1, 2, 0]], dtype=np.int16)
    np.testing.assert_array_equal(draws["counts"], expected)
    assert draws["counts"].dtype == np.int16


def test_make_bootstrap_draws_deterministic_and_seed_sensitive():
    subjects = np.array([f"S{i:02d}" for i in range(10)])
    ever = np.array([False] * 6 + [True] * 4)
    first = make_bootstrap_draws(subjects, ever, n_boot=40, seed=7)
    second = make_bootstrap_draws(subjects, ever, n_boot=40, seed=7)
    other = make_bootstrap_draws(subjects, ever, n_boot=40, seed=8)
    np.testing.assert_array_equal(first["counts"], second["counts"])
    np.testing.assert_array_equal(first["subjects"], second["subjects"])
    assert not np.array_equal(first["counts"], other["counts"])


def test_make_bootstrap_draws_large_n_boot_cannot_overflow_int16():
    draws = make_bootstrap_draws(
        ["A", "B", "C", "D"], [False, False, True, True], n_boot=40000, seed=0)
    assert draws["counts"].shape == (40000, 4)
    assert draws["counts"].dtype == np.int16
    # Counts are per-replicate subject multiplicities bounded by the 2-subject strata,
    # independent of how many replicates are requested.
    assert draws["counts"].max() <= 2
    assert np.all(draws["counts"].sum(axis=1) == 4)


def test_draws_from_predictions_uses_sorted_subjects_and_ever_mci():
    draws = draws_from_predictions(
        ["S2", "S1", "S2", "S1", "S3"], [1, 0, 1, 0, 1], n_boot=10, seed=5
    )
    assert draws["subjects"].tolist() == ["S1", "S2", "S3"]
    assert draws["ever_mci"].tolist() == [False, True, True]
    assert draws["counts"].shape == (10, 3)
    assert draws["rng_seed"] == 5


def test_draws_from_predictions_marks_subject_ever_mci_from_any_session():
    draws = draws_from_predictions(["M", "M", "C", "C"], [0, 1, 0, 0], n_boot=3, seed=0)
    assert draws["subjects"].tolist() == ["C", "M"]
    assert draws["ever_mci"].tolist() == [False, True]


def test_draws_from_predictions_sorts_numeric_subject_ids_as_strings():
    draws = draws_from_predictions([2, 10, 2, 10], [0, 1, 0, 1], n_boot=2, seed=0)
    assert draws["subjects"].tolist() == ["10", "2"]
    assert draws["ever_mci"].tolist() == [True, False]


def test_draws_from_predictions_accepts_booleans():
    draws = draws_from_predictions(["A", "B", "A"], np.array([True, False, True]), 3, 0)
    assert draws["subjects"].tolist() == ["A", "B"]
    assert draws["ever_mci"].tolist() == [True, False]


def test_bootstrap_ci_drops_draws_missing_a_class():
    subject_ids = np.array(["A", "B"])
    draws = _tiny_draws([[2, 0], [0, 2], [1, 1], [0, 0]])
    result = bootstrap_seed_mean_ci(
        np.array([1, 0]),
        np.array([0.9, 0.1]),
        np.array([1, 0]),
        np.array([0, 0]),
        subject_ids,
        draws,
        metric="auc",
    )
    assert result["n_draws"] == 1  # only the [1, 1] draw has both classes
    assert result["mean"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0
    assert result["ci_method"] == BOOT_METHOD


def test_bootstrap_ci_all_invalid_draws_returns_nan_ci():
    draws = _tiny_draws([[2, 0], [0, 2]])
    result = bootstrap_seed_mean_ci(
        np.array([1, 0]),
        np.array([0.9, 0.1]),
        np.array([1, 0]),
        np.array([0, 0]),
        np.array(["A", "B"]),
        draws,
        metric="auc",
    )
    assert result["n_draws"] == 0
    assert result["mean"] == 1.0
    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])


def test_bootstrap_acc_is_nan_when_draw_has_rows_but_one_class():
    # Draw 0 weights only subject A (positive): rows exist but specificity is undefined,
    # so accuracy must be NaN and the replicate dropped. Draw 1 has both classes.
    subject_ids = np.array(["A", "B"])
    draws = _tiny_draws([[1, 0], [1, 1]])
    result = bootstrap_seed_mean_ci(
        np.array([1, 0]),
        np.array([0.9, 0.1]),
        np.array([1, 0]),
        np.array([0, 0]),
        subject_ids,
        draws,
        metric="acc",
    )
    assert result["n_draws"] == 1  # only draw 1 has both classes
    assert result["mean"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0


def test_bootstrap_acc_weights_sessions_by_subject_draw_count():
    subject_ids = np.array(["A", "B"])
    result = bootstrap_seed_mean_ci(
        np.array([1, 0]),
        np.array([0.9, 0.9]),
        np.array([1, 1]),  # B is misclassified
        np.array([0, 0]),
        subject_ids,
        _tiny_draws([[3, 1]]),
        metric="acc",
    )
    assert result["mean"] == pytest.approx(0.5)  # unweighted observed accuracy
    assert result["ci_low"] == pytest.approx(0.75)  # A x3 correct, B x1 wrong
    assert result["ci_high"] == pytest.approx(0.75)


def test_bootstrap_ci_averages_metric_over_seeds():
    subject_ids = np.tile(np.array(["S0", "S1", "S2", "S3"]), 2)
    draws = {
        "subjects": np.array(["S0", "S1", "S2", "S3"]),
        "ever_mci": np.array([True, True, False, False]),
        "counts": np.ones((1, 4), dtype=np.int16),
        "rng_seed": 0,
    }
    result = bootstrap_seed_mean_ci(
        np.array([1, 1, 0, 0, 1, 1, 0, 0]),
        np.array([0.9, 0.8, 0.2, 0.1, 0.6, 0.4, 0.6, 0.4]),
        np.array([1, 1, 0, 0, 1, 0, 1, 0]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        subject_ids,
        draws,
        metric="acc",
    )
    assert result["n_seeds"] == 2
    assert result["mean"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert result["ci_low"] == pytest.approx(0.75)
    assert result["ci_high"] == pytest.approx(0.75)


def test_bootstrap_multi_seed_nan_propagates_before_dropping():
    # Draw 0 weights all four subjects; draw 1 weights only seed 0's subjects, so seed 1
    # has no rows in that replicate. The reference uses np.mean over seeds (not nanmean),
    # so draw 1 is NaN and is dropped as a whole.
    subject_ids = np.array(["S0", "S1", "S2", "S3"])
    draws = {
        "subjects": subject_ids.copy(),
        "ever_mci": np.array([True, False, True, False]),
        "counts": np.array([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=np.int16),
        "rng_seed": 0,
    }
    result = bootstrap_seed_mean_ci(
        np.array([1, 0, 1, 0]),
        np.array([0.9, 0.1, 0.7, 0.7]),
        np.array([1, 0, 1, 1]),
        np.array([0, 0, 1, 1]),
        subject_ids,
        draws,
        metric="acc",
    )
    # seed 0 accuracy 1.0, seed 1 accuracy 0.5; draw 0 mean = 0.75, draw 1 dropped.
    assert result["mean"] == pytest.approx(0.75)
    assert result["n_draws"] == 1
    assert result["ci_low"] == pytest.approx(0.75)
    assert result["ci_high"] == pytest.approx(0.75)


def test_bootstrap_observed_mean_skips_nan_seed():
    # Seed 1 contains only a positive row, so its AUC is undefined; the observed mean
    # skips it, while the NaN propagates through np.mean into every seed-mean draw.
    subject_ids = np.array(["P", "N", "P"])
    draws = {
        "subjects": np.array(["P", "N"]),
        "ever_mci": np.array([True, False]),
        "counts": np.array([[1, 1]], dtype=np.int16),
        "rng_seed": 0,
    }
    result = bootstrap_seed_mean_ci(
        np.array([1, 0, 1]),
        np.array([0.9, 0.1, 0.8]),
        np.array([1, 0, 1]),
        np.array([0, 0, 1]),
        subject_ids,
        draws,
        metric="auc",
    )
    assert result["mean"] == 1.0  # seed 1 AUC is NaN and skipped
    assert result["n_draws"] == 0  # seed 1's NaN invalidates every seed-mean draw
    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])


def test_bootstrap_ci_uses_linear_percentile_interpolation():
    # Four valid replicates with seed-mean accuracies 0.2, 0.4, 0.6, 0.8.
    subject_ids = np.array(["P1", "P2", "N1", "N2"])
    draws = {
        "subjects": subject_ids.copy(),
        "ever_mci": np.array([True, True, False, False]),
        "counts": np.array(
            [[1, 4, 1, 4], [2, 3, 2, 3], [3, 2, 3, 2], [4, 1, 4, 1]], dtype=np.int16),
        "rng_seed": 0,
    }
    result = bootstrap_seed_mean_ci(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.6, 0.4, 0.1]),
        np.array([1, 0, 0, 1]),
        np.zeros(4, dtype=int),
        subject_ids,
        draws,
        metric="acc",
    )
    values = np.array([0.2, 0.4, 0.6, 0.8])
    assert result["n_draws"] == 4
    assert result["ci_low"] == pytest.approx(np.percentile(values, 2.5, method="linear"))
    assert result["ci_high"] == pytest.approx(np.percentile(values, 97.5, method="linear"))
    assert result["ci_low"] == pytest.approx(0.215)  # not the nearest-order 0.2
    assert result["ci_high"] == pytest.approx(0.785)  # not the nearest-order 0.8


def test_constrained_fallback_positive_j_tie_and_aggregation():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.8, 0.7, 0.6, 0.5, 0.4, 0.9, 0.8, 0.7, 0.5, 0.4])
    threshold, feasible = constrained_youden_threshold(y, p, sen_min=0.99, spec_min=0.99)
    assert feasible is False
    assert threshold == youden_threshold(y, p) == 0.9

    # Apply the documented prob >= threshold rule.
    y_pred = (p >= threshold).astype(int)
    assert y_pred.sum() == 1
    assert y_pred[5] == 1  # only the positive at 0.9

    seeds = np.zeros(len(y), dtype=int)
    per_seed = per_seed_metrics(
        y, p, y_pred, seeds, variants=np.array(["constrained"] * len(y)))
    group = per_seed[(0, "constrained")]
    assert group["acc"] == pytest.approx(0.6)  # 1 TP + 5 TN out of 10
    assert group["sen"] == pytest.approx(0.2)  # 1 of 5 positives
    assert group["spec"] == pytest.approx(1.0)  # 5 of 5 negatives

    subject_ids = np.array([f"S{i}" for i in range(len(y))])
    draws = {
        "subjects": subject_ids.copy(),
        "ever_mci": y.astype(bool),
        "counts": np.ones((1, len(y)), dtype=np.int16),
        "rng_seed": 0,
    }
    result = bootstrap_seed_mean_ci(y, p, y_pred, seeds, subject_ids, draws, metric="acc")
    assert result["mean"] == pytest.approx(group["acc"])
    assert result["ci_low"] == pytest.approx(0.6)
    assert result["ci_high"] == pytest.approx(0.6)
    assert result["n_draws"] == 1


def test_bootstrap_ci_percentiles_contain_observed_seed_mean():
    rng = np.random.default_rng(11)
    n_subjects, n_seeds = 30, 4
    subject_ids = np.array([f"S{i:02d}" for i in range(n_subjects)])
    y_subject = np.array([1, 0] * 15)

    p_parts, y_pred_parts = [], []
    for _ in range(n_seeds):
        p = np.clip(rng.normal(0.5 + 0.3 * (2 * y_subject - 1), 0.18), 0.01, 0.99)
        p_parts.append(p)
        y_pred_parts.append((p >= 0.5).astype(int))

    y_true = np.tile(y_subject, n_seeds)
    subject_all = np.tile(subject_ids, n_seeds)
    seeds = np.repeat(np.arange(n_seeds), n_subjects)
    prob = np.concatenate(p_parts)
    y_pred = np.concatenate(y_pred_parts)
    draws = draws_from_predictions(subject_all, y_true, n_boot=400, seed=20261202)

    for metric in ALL_METRICS:
        result = bootstrap_seed_mean_ci(
            y_true, prob, y_pred, seeds, subject_all, draws, metric=metric
        )
        assert np.isfinite([result["mean"], result["ci_low"], result["ci_high"]]).all()
        assert result["ci_low"] <= result["mean"] <= result["ci_high"]
        assert result["n_draws"] > 300
        assert result["n_seeds"] == n_seeds
        assert result["ci_method"] == BOOT_METHOD
        again = bootstrap_seed_mean_ci(
            y_true, prob, y_pred, seeds, subject_all, draws, metric=metric
        )
        assert result == again


def test_ppv_npv_hand_computed_confusion_matrix():
    # TP=3 FP=1 TN=4 FN=2
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])
    out = _classification_metrics(y, np.linspace(0, 1, 10), y_pred)
    assert out["ppv"] == pytest.approx(3 / 4)
    assert out["npv"] == pytest.approx(4 / 6)
    assert out["sen"] == pytest.approx(3 / 5)
    assert out["spec"] == pytest.approx(4 / 5)
    assert list(out) == ["auc", "acc", "sen", "spec", "ppv", "npv"]
    assert METRICS == ("auc", "acc", "sen", "spec")


def test_ppv_npv_undefined_is_nan():
    y = np.array([1, 1, 0, 0])
    none_pos = _classification_metrics(y, np.array([.1, .2, .3, .4]), np.zeros(4, int))
    assert np.isnan(none_pos["ppv"]) and none_pos["npv"] == pytest.approx(0.5)
    none_neg = _classification_metrics(y, np.array([.1, .2, .3, .4]), np.ones(4, int))
    assert np.isnan(none_neg["npv"]) and none_neg["ppv"] == pytest.approx(0.5)


def test_ppv_npv_weighted_draw_matches_naive_resample():
    y = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])
    prob = np.zeros(6)
    # replicate 0: resample sessions [0, 0, 2, 3, 4, 5]; replicate 1: [1, 3, 3, 3, 5, 5]
    # (no predicted positives -> PPV NaN)
    picks = [[0, 0, 2, 3, 4, 5], [1, 3, 3, 3, 5, 5]]
    weights = np.array([np.bincount(p, minlength=6) for p in picks], dtype=float)
    for metric in ("ppv", "npv"):
        got = _draw_metric(metric, y, prob, y_pred, weights)
        for b, p in enumerate(picks):
            yy, pp = y[p], y_pred[p]
            if metric == "ppv":
                naive = (((pp == 1) & (yy == 1)).sum() / (pp == 1).sum()
                         if (pp == 1).any() else np.nan)
            else:
                naive = (((pp == 0) & (yy == 0)).sum() / (pp == 0).sum()
                         if (pp == 0).any() else np.nan)
            np.testing.assert_allclose(got[b], naive, equal_nan=True)
    assert np.isnan(_draw_metric("ppv", y, prob, y_pred, weights)[1])


def test_undefined_replicate_dropped_from_ppv_ci():
    y = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0])  # only session 0 predicted positive
    subjects = np.array(["a", "b", "c", "d"])
    counts = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [2, 0, 1, 1]], dtype=np.int16)
    draws = {"subjects": subjects, "ever_mci": y.astype(bool), "counts": counts, "rng_seed": 0}
    out = bootstrap_seed_mean_ci(y, np.zeros(4), y_pred, np.zeros(4, int), subjects, draws,
                                 metric="ppv")
    assert out["n_draws"] == 2 and out["mean"] == pytest.approx(1.0)
