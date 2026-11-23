
import numpy as np


def conformal_quantile(scores, alpha_tail):
    """
    Calculate a finite-sample conformal quantile
    for one tail of the prediction interval.
    """
    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("Scores must be a nonempty 1D array.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores must be finite.")

    if not 0 < alpha_tail < 1:
        raise ValueError("alpha_tail must be between 0 and 1.")

    m = len(scores)
    k = int(np.ceil((m + 1) * (1 - alpha_tail)))

    if k > m:
        return np.inf

    sorted_scores = np.sort(scores)
    return float(sorted_scores[k - 1])



def calibrate(
    y_cal,
    lower_cal,
    upper_cal,
    group_cal=None,
    alpha=0.10,
    conditional=False
):
    """
    Compute lower-tail and upper-tail conformal corrections.

    Supports pooled (marginal) or group-conditional calibration.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    y_cal = np.asarray(y_cal, dtype=float)
    lower_cal = np.asarray(lower_cal, dtype=float)
    upper_cal = np.asarray(upper_cal, dtype=float)

    if any(arr.ndim != 1 for arr in
           (y_cal, lower_cal, upper_cal)):
        raise ValueError("Inputs must be 1D arrays.")

    if not (len(y_cal) == len(lower_cal) == len(upper_cal)):
        raise ValueError("Calibration arrays must have equal lengths.")

    if len(y_cal) == 0:
        raise ValueError("Calibration data cannot be empty.")

    if not all(np.all(np.isfinite(arr)) for arr in
               (y_cal, lower_cal, upper_cal)):
        raise ValueError("Calibration arrays must contain finite values.")

    if np.any(lower_cal > upper_cal):
        raise ValueError("Lower predictions cannot exceed upper predictions.")

    lower_scores = lower_cal - y_cal
    upper_scores = y_cal - upper_cal
    alpha_tail = alpha / 2

    if not conditional:
        return {
            "conditional": False,
            "alpha": alpha,
            "lower": conformal_quantile(lower_scores, alpha_tail),
            "upper": conformal_quantile(upper_scores, alpha_tail)
        }

    if group_cal is None:
        raise ValueError("Group labels are required for conditional calibration.")

    group_cal = np.asarray(group_cal)

    if group_cal.ndim != 1 or len(group_cal) != len(y_cal):
        raise ValueError("Group labels must be a 1D array matching y_cal.")

    if not np.all(np.isin(group_cal, [0, 1])):
        raise ValueError("Group labels must be 0 or 1.")

    corrections = {}

    for group in (0, 1):
        mask = group_cal == group

        if not np.any(mask):
            raise ValueError(f"No calibration observations for group {group}.")

        corrections[group] = {
            "lower": conformal_quantile(lower_scores[mask], alpha_tail),
            "upper": conformal_quantile(upper_scores[mask], alpha_tail)
        }

    return {
        "conditional": True,
        "alpha": alpha,
        "groups": corrections
    }

def predict_intervals(
    lower_test,
    upper_test,
    group_test,
    corrections
):
    """
    Construct prediction intervals using calibration corrections.

    Returns lower and upper bounds in original test-row order.
    """
    lower_test = np.asarray(lower_test, dtype=float)
    upper_test = np.asarray(upper_test, dtype=float)

    if lower_test.ndim != 1 or upper_test.ndim != 1:
        raise ValueError("Test predictions must be 1D arrays.")

    if len(lower_test) != len(upper_test):
        raise ValueError("Test prediction arrays must have equal lengths.")

    if not np.all(np.isfinite(lower_test)) or not np.all(
        np.isfinite(upper_test)
    ):
        raise ValueError("Test predictions must be finite.")

    if np.any(lower_test > upper_test):
        raise ValueError("Lower predictions cannot exceed upper predictions.")

    if not corrections["conditional"]:
        interval_lower = lower_test - corrections["lower"]
        interval_upper = upper_test + corrections["upper"]
        return interval_lower, interval_upper

    if group_test is None:
        raise ValueError("Group labels required for conditional intervals.")

    group_test = np.asarray(group_test)

    if group_test.ndim != 1 or len(group_test) != len(lower_test):
        raise ValueError("Group labels must match test prediction lengths.")

    if not np.all(np.isin(group_test, [0, 1])):
        raise ValueError("Group labels must be 0 or 1.")

    interval_lower = np.empty_like(lower_test)
    interval_upper = np.empty_like(upper_test)

    for group in (0, 1):
        mask = group_test == group

        if not np.any(mask):
            continue

        if group not in corrections["groups"]:
            raise ValueError(f"Missing corrections for group {group}.")

        interval_lower[mask] = (
            lower_test[mask] - corrections["groups"][group]["lower"]
        )

        interval_upper[mask] = (
            upper_test[mask] + corrections["groups"][group]["upper"]
        )

    return interval_lower, interval_upper
