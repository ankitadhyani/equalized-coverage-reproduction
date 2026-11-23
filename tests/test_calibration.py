
import numpy as np
import pytest
from independent_calibration.calibration import conformal_quantile,calibrate,predict_intervals


def test_conformal_quantile():
    scores = np.arange(1, 11)

    result = conformal_quantile(scores, alpha_tail=0.10)

    assert result == 10.0


def test_small_calibration_sample():
    scores = np.array([1, 2, 3, 4, 5])

    result = conformal_quantile(scores, alpha_tail=0.05)

    assert np.isinf(result)
def test_marginal_calibration():
    y = np.zeros(20)
    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)

    result = calibrate(y, lower, upper)

    assert result["conditional"] is False
    assert result["lower"] == -1.0
    assert result["upper"] == -1.0


def test_group_conditional_calibration():
    y = np.zeros(40)
    lower = np.concatenate([
        np.full(20, -1.0),
        np.full(20, -2.0)
    ])
    upper = -lower
    groups = np.array([0] * 20 + [1] * 20)

    result = calibrate(
        y, lower, upper,
        group_cal=groups,
        conditional=True
    )

    assert result["groups"][0]["lower"] == -1.0
    assert result["groups"][0]["upper"] == -1.0
    assert result["groups"][1]["lower"] == -2.0
    assert result["groups"][1]["upper"] == -2.0


def test_missing_group():
    y = np.zeros(20)
    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)
    groups = np.zeros(20, dtype=int)

    import pytest

    with pytest.raises(ValueError, match="No calibration observations"):
        calibrate(
            y, lower, upper,
            group_cal=groups,
            conditional=True
        )
def test_marginal_prediction_intervals():
    corrections = {
        "conditional": False,
        "lower": 1.0,
        "upper": 2.0
    }

    lower, upper = predict_intervals(
        np.array([5.0, 10.0]),
        np.array([8.0, 12.0]),
        None,
        corrections
    )

    np.testing.assert_array_equal(lower, [4.0, 9.0])
    np.testing.assert_array_equal(upper, [10.0, 14.0])


def test_conditional_prediction_intervals():
    corrections = {
        "conditional": True,
        "groups": {
            0: {"lower": 1.0, "upper": 2.0},
            1: {"lower": 3.0, "upper": 4.0}
        }
    }

    lower, upper = predict_intervals(
        np.array([5.0, 10.0, 7.0]),
        np.array([8.0, 12.0, 9.0]),
        np.array([1, 0, 1]),
        corrections
    )

    np.testing.assert_array_equal(lower, [2.0, 9.0, 4.0])
    np.testing.assert_array_equal(upper, [12.0, 14.0, 13.0])


def test_missing_test_group_labels():
    corrections = {
        "conditional": True,
        "groups": {
            0: {"lower": 1.0, "upper": 1.0},
            1: {"lower": 2.0, "upper": 2.0}
        }
    }

    

    with pytest.raises(ValueError, match="Group labels required"):
        predict_intervals(
            np.array([5.0]),
            np.array([8.0]),
            None,
            corrections
        )
def test_quantile_with_ties():
    scores = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])

    result = conformal_quantile(scores, alpha_tail=0.10)

    assert result == 5.0


def test_negative_quantile_correction():
    scores = np.full(20, -2.0)

    result = conformal_quantile(scores, alpha_tail=0.05)

    assert result == -2.0


def test_infinite_interval_correction():
    y = np.zeros(5)
    lower = np.full(5, -1.0)
    upper = np.full(5, 1.0)

    corrections = calibrate(y, lower, upper)

    interval_lower, interval_upper = predict_intervals(
        np.array([-1.0]),
        np.array([1.0]),
        None,
        corrections
    )

    assert np.isneginf(interval_lower[0])
    assert np.isposinf(interval_upper[0])


def test_calibration_length_mismatch():
    with pytest.raises(ValueError, match="equal lengths"):
        calibrate(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, 1.0]),
            np.array([2.0, 3.0, 4.0])
        )


def test_invalid_alpha():
    with pytest.raises(ValueError, match="alpha"):
        calibrate(
            np.zeros(20),
            np.zeros(20),
            np.ones(20),
            alpha=1.0
        )


def test_small_conditional_group():
    y = np.zeros(25)
    lower = np.full(25, -1.0)
    upper = np.full(25, 1.0)
    groups = np.array([0] * 20 + [1] * 5)

    corrections = calibrate(
        y, lower, upper,
        group_cal=groups,
        conditional=True
    )

    assert np.isfinite(corrections["groups"][0]["lower"])
    assert np.isinf(corrections["groups"][1]["lower"])
    assert np.isinf(corrections["groups"][1]["upper"])


def test_conditional_original_row_order():
    corrections = {
        "conditional": True,
        "groups": {
            0: {"lower": 1.0, "upper": 1.0},
            1: {"lower": 2.0, "upper": 2.0}
        }
    }

    lower, upper = predict_intervals(
        np.array([10.0, 20.0, 30.0, 40.0]),
        np.array([12.0, 22.0, 32.0, 42.0]),
        np.array([1, 0, 1, 0]),
        corrections
    )

    np.testing.assert_array_equal(lower, [8.0, 19.0, 28.0, 39.0])
    np.testing.assert_array_equal(upper, [14.0, 23.0, 34.0, 43.0])


def test_cp_end_to_end():
    # CP uses mean predictions for both endpoints.
    y_cal = np.zeros(20)
    mean_cal = np.ones(20)

    corrections = calibrate(
        y_cal,
        mean_cal,
        mean_cal,
        alpha=0.10
    )

    mean_test = np.array([2.0, 3.0])

    lower, upper = predict_intervals(
        mean_test,
        mean_test,
        None,
        corrections
    )

    np.testing.assert_allclose(lower, [1.0, 2.0])
    np.testing.assert_allclose(upper, [1.0, 2.0])


def test_cqr_end_to_end():
    # CQR uses predicted lower and upper quantiles.
    y_cal = np.zeros(20)
    lower_cal = np.full(20, -2.0)
    upper_cal = np.full(20, 3.0)

    corrections = calibrate(
        y_cal,
        lower_cal,
        upper_cal,
        alpha=0.10
    )

    lower_test = np.array([4.0, 5.0])
    upper_test = np.array([8.0, 9.0])

    lower, upper = predict_intervals(
        lower_test,
        upper_test,
        None,
        corrections
    )

    np.testing.assert_allclose(lower, [6.0, 7.0])
    np.testing.assert_allclose(upper, [5.0, 6.0])


def test_against_authors_asymmetric_cqr():
    from nonconformist.nc import QuantileRegAsymmetricErrFunc

    # Twenty calibration observations ensure k <= m.
    y_cal = np.linspace(0.0, 19.0, 20)
    lower_cal = y_cal - np.linspace(0.5, 2.0, 20)
    upper_cal = y_cal + np.linspace(1.0, 3.0, 20)

    # Our independent implementation
    ours = calibrate(
        y_cal, lower_cal, upper_cal, alpha=0.10
    )

    # Authors' asymmetric implementation
    authors = QuantileRegAsymmetricErrFunc()

    predictions = np.column_stack(
        (lower_cal, upper_cal)
    )

    scores = authors.apply(predictions, y_cal)
    thresholds = authors.apply_inverse(
        scores, significance=0.10
    )

    np.testing.assert_allclose(
        [ours["lower"], ours["upper"]],
        thresholds[:, 0]
    )

def test_small_sample_difference_from_authors():
    from nonconformist.nc import QuantileRegAsymmetricErrFunc

    y_cal = np.zeros(5)
    lower_cal = np.full(5, -1.0)
    upper_cal = np.full(5, 1.0)

    ours = calibrate(
        y_cal, lower_cal, upper_cal, alpha=0.10
    )

    authors = QuantileRegAsymmetricErrFunc()

    predictions = np.column_stack(
        (lower_cal, upper_cal)
    )

    scores = authors.apply(predictions, y_cal)
    author_thresholds = authors.apply_inverse(
        scores, significance=0.10
    )

    # Our finite-sample convention
    assert np.isposinf(ours["lower"])
    assert np.isposinf(ours["upper"])

    # Authors' implementation clips the rank
    assert np.all(np.isfinite(author_thresholds))


def test_crossed_interval_preserved():
    corrections = {
        "conditional": False,
        "lower": -2.0,
        "upper": -3.0
    }

    lower, upper = predict_intervals(
        np.array([4.0]),
        np.array([8.0]),
        None,
        corrections
    )

    assert lower[0] == 6.0
    assert upper[0] == 5.0

    # A crossed interval represents an empty set.
    assert lower[0] > upper[0]


def test_invalid_group_label():
    y = np.zeros(20)
    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)

    groups = np.array([0] * 10 + [2] * 10)

    with pytest.raises(ValueError, match="Group labels"):
        calibrate(
            y, lower, upper,
            group_cal=groups,
            conditional=True
        )


def test_invalid_prediction_bounds():
    y = np.zeros(20)

    lower = np.full(20, 3.0)
    upper = np.full(20, 1.0)

    with pytest.raises(ValueError, match="Lower predictions"):
        calibrate(y, lower, upper)


def test_nonfinite_calibration_data():
    y = np.zeros(20)
    y[0] = np.nan

    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)

    with pytest.raises(ValueError, match="finite"):
        calibrate(y, lower, upper)


def test_prediction_length_mismatch():
    corrections = {
        "conditional": False,
        "lower": 1.0,
        "upper": 1.0
    }

    with pytest.raises(ValueError, match="equal lengths"):
        predict_intervals(
            np.array([1.0, 2.0]),
            np.array([3.0]),
            None,
            corrections
        )

def test_hand_calculated_group_quantiles():
    # Each group has 20 calibration observations.
    # At alpha=0.10, each tail uses:
    # k = ceil(21 * 0.95) = 20.

    groups = np.array([0, 1] * 20)

    y_cal = np.zeros(40)

    # Different scores for each group.
    lower_scores = np.empty(40)
    upper_scores = np.empty(40)

    lower_scores[groups == 0] = np.arange(20)[::-1]
    lower_scores[groups == 1] = np.arange(20, 40)[::-1]

    upper_scores[groups == 0] = np.arange(5, 25)[::-1]
    upper_scores[groups == 1] = np.arange(10, 30)[::-1]

    # With y=0:
    # E_lo = lower_cal
    # E_hi = -upper_cal
    lower_cal = lower_scores
    upper_cal = -upper_scores

    # For valid lower <= upper predictions,
    # use CP-style identical endpoints instead
    # with independently chosen residual scores.
    # Here we test quantile selection directly.

    assert conformal_quantile(
        lower_scores[groups == 0], 0.05
    ) == 19.0

    assert conformal_quantile(
        lower_scores[groups == 1], 0.05
    ) == 39.0

    assert conformal_quantile(
        upper_scores[groups == 0], 0.05
    ) == 24.0

    assert conformal_quantile(
        upper_scores[groups == 1], 0.05
    ) == 29.0

def test_numerical_worked_example():
    y_cal = np.arange(1.0, 21.0)
    mean_cal = np.zeros(20)

    corrections = calibrate(
        y_cal,
        mean_cal,
        mean_cal,
        alpha=0.10
    )

    assert corrections["lower"] == -1.0
    assert corrections["upper"] == 20.0

    lower, upper = predict_intervals(
        np.array([10.0]),
        np.array([10.0]),
        None,
        corrections
    )

    np.testing.assert_allclose(lower, [11.0])
    np.testing.assert_allclose(upper, [30.0])

def test_interval_coverage_calculation():
    y_test = np.array([2.0, 5.0, 8.0, 10.0])

    lower = np.array([1.0, 4.0, 6.0, 11.0])
    upper = np.array([3.0, 6.0, 9.0, 13.0])

    covered = (lower <= y_test) & (y_test <= upper)

    np.testing.assert_array_equal(
        covered, [True, True, True, False]
    )

    assert np.mean(covered) == 0.75


def test_empty_interval_has_zero_coverage():
    y_test = np.array([5.5])

    lower = np.array([6.0])
    upper = np.array([5.0])

    covered = (lower <= y_test) & (y_test <= upper)

    assert not covered[0]
    assert np.mean(covered) == 0.0

def test_nan_group_labels():
    y = np.zeros(20)
    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)

    groups = np.array([0.0] * 10 + [np.nan] * 10)

    with pytest.raises(ValueError, match="Group labels"):
        calibrate(
            y, lower, upper,
            group_cal=groups,
            conditional=True
        )


def test_multidimensional_calibration_input():
    y = np.zeros((20, 1))
    lower = np.full(20, -1.0)
    upper = np.full(20, 1.0)

    with pytest.raises(ValueError, match="1D arrays"):
        calibrate(y, lower, upper)


def test_nonfinite_test_predictions():
    corrections = {
        "conditional": False,
        "lower": 1.0,
        "upper": 1.0
    }

    lower = np.array([1.0, np.nan])
    upper = np.array([3.0, 4.0])

    with pytest.raises(ValueError, match="finite"):
        predict_intervals(
            lower, upper, None, corrections
        )


def test_missing_group_corrections():
    corrections = {
        "conditional": True,
        "groups": {
            0: {"lower": 1.0, "upper": 1.0}
        }
    }

    with pytest.raises(ValueError, match="Missing corrections"):
        predict_intervals(
            np.array([2.0, 3.0]),
            np.array([4.0, 5.0]),
            np.array([0, 1]),
            corrections
        )

def test_empirical_coverage_exchangeable_data():
    rng = np.random.default_rng(42)

    # Independent calibration and test responses
    y_cal = rng.normal(0, 1, size=2000)
    y_test = rng.normal(0, 1, size=10000)

    # Fixed model predicts zero
    mean_cal = np.zeros(len(y_cal))
    mean_test = np.zeros(len(y_test))

    corrections = calibrate(
        y_cal,
        mean_cal,
        mean_cal,
        alpha=0.10,
        conditional=False
    )

    interval_lower, interval_upper = predict_intervals(
        mean_test,
        mean_test,
        None,
        corrections
    )

    covered = (
        (interval_lower <= y_test) &
        (y_test <= interval_upper)
    )

    empirical_coverage = np.mean(covered)

    print(f"Empirical coverage: {empirical_coverage:.4f}")

    # Statistical tolerance, not an exact guarantee
    assert 0.87 <= empirical_coverage <= 0.93

def test_group_conditional_empirical_coverage():
    rng = np.random.default_rng(123)

    n_cal = 2000
    n_test = 5000

    # Independent calibration samples for each group
    y_cal = np.concatenate([
        rng.normal(0, 1, n_cal),
        rng.normal(0, 3, n_cal)
    ])

    group_cal = np.array(
        [0] * n_cal + [1] * n_cal
    )

    # Independent test samples for each group
    y_test = np.concatenate([
        rng.normal(0, 1, n_test),
        rng.normal(0, 3, n_test)
    ])

    group_test = np.array(
        [0] * n_test + [1] * n_test
    )

    # Fixed mean predictions
    mean_cal = np.zeros(len(y_cal))
    mean_test = np.zeros(len(y_test))

    corrections = calibrate(
        y_cal,
        mean_cal,
        mean_cal,
        group_cal=group_cal,
        alpha=0.10,
        conditional=True
    )

    lower, upper = predict_intervals(
        mean_test,
        mean_test,
        group_test,
        corrections
    )

    for group in (0, 1):
        mask = group_test == group

        coverage = np.mean(
            (lower[mask] <= y_test[mask]) &
            (y_test[mask] <= upper[mask])
        )

        print(f"Group {group} coverage: {coverage:.4f}")

        assert 0.87 <= coverage <= 0.93

    # Group 1 has greater response variability,
    # so its calibrated interval should be wider.
    width_0 = np.mean(upper[group_test == 0] - lower[group_test == 0])
    width_1 = np.mean(upper[group_test == 1] - lower[group_test == 1])

    assert width_1 > width_0

def test_calibration_permutation_invariance():
    rng = np.random.default_rng(2026)

    y = rng.normal(0, 1, 40)
    lower = y - rng.uniform(0.5, 2.0, 40)
    upper = y + rng.uniform(0.5, 2.0, 40)
    groups = np.array([0] * 20 + [1] * 20)

    original = calibrate(
        y, lower, upper,
        group_cal=groups,
        conditional=True
    )

    permutation = rng.permutation(40)

    shuffled = calibrate(
        y[permutation],
        lower[permutation],
        upper[permutation],
        group_cal=groups[permutation],
        conditional=True
    )

    for group in (0, 1):
        assert original["groups"][group] == shuffled["groups"][group]


def test_pooled_vs_conditional_thresholds():
    # Group 0 and group 1 have different residuals.
    y = -np.arange(40, dtype=float)
    predictions = np.zeros(40)
    groups = np.array([0] * 20 + [1] * 20)

    pooled = calibrate(
        y, predictions, predictions,
        alpha=0.10
    )

    conditional = calibrate(
        y, predictions, predictions,
        group_cal=groups,
        alpha=0.10,
        conditional=True
    )

    # Pooled: k = ceil(41 * 0.95) = 39.
    assert pooled["lower"] == 38.0

    # Groupwise: k = ceil(21 * 0.95) = 20.
    assert conditional["groups"][0]["lower"] == 19.0
    assert conditional["groups"][1]["lower"] == 39.0


def test_inclusive_interval_boundaries():
    y_test = np.array([2.0, 5.0, 8.0, 11.0])
    lower = np.array([2.0, 4.0, 7.0, 9.0])
    upper = np.array([3.0, 5.0, 8.0, 10.0])

    covered = (lower <= y_test) & (y_test <= upper)

    np.testing.assert_array_equal(
        covered,
        [True, True, True, False]
    )

    assert np.mean(covered) == 0.75
