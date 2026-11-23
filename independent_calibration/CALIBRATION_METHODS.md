# Independent CP/CQR Calibration — Methods and Validation

**Project:** Conformal Inference & Fairness  
**Paper:** Romano et al. (2020), *With Malice Toward None: Assessing Uncertainty via Equalized Coverage*  
**Workstream:** Member 2 — Independent calibration  
**Date:** November 23, 2026

## 1. Objective and scope

This module independently implements the calibration stage of conformal prediction (CP) and conformalized quantile regression (CQR), including pooled (marginal) and binary group-conditional calibration. Its purpose is to demonstrate and verify the conformal score calculation, finite-sample quantile rule, and prediction-interval construction used in the team's study of equalized coverage.

It **does not** reimplement the authors' neural networks, model-fitting procedures, MEPS reproduction, synthetic-data generator, or multi-seed simulation experiments. It accepts predictions already produced by a fitted model. The training and prediction components remain external to this module.

**Files:**

- `independent_calibration/calibration.py` — independent calibration and interval-construction functions.
- `tests/test_calibration.py` — standalone unit, reference-comparison, and coverage-sanity tests.
- `independent_calibration/CALIBRATION_METHODS.md` — this methods and handoff note.

## 2. Selected calibration formulation

The team's implementation plan selects **separate lower-tail and upper-tail conformal corrections** with total target miscoverage `alpha = 0.10`. Each tail receives `alpha_tail = alpha / 2 = 0.05`. This is the asymmetric, two-tail formulation; it is **not** the symmetric CQR approach based on the single score `max(q_lo(x)-y, y-q_hi(x))`.

For a calibration observation `(x_i, y_i)`, the model provides lower and upper initial predictions `q_lo(x_i)` and `q_hi(x_i)`. Define:

\[
E_{\mathrm{lo},i}=\hat q_{\mathrm{lo}}(x_i)-y_i,\qquad
E_{\mathrm{hi},i}=y_i-\hat q_{\mathrm{hi}}(x_i).
\]

For ordinary CP in this module, supply the fitted conditional mean `mu_hat(x_i)` as **both** `q_lo` and `q_hi`. For CQR, supply the fitted lower- and upper-quantile predictions. The same calibration functions then work for either model type.

For a calibration subset containing `m` observations and tail miscoverage `alpha_tail`, compute the rank

\[
k=\left\lceil (m+1)(1-\alpha_{\mathrm{tail}})\right\rceil.
\]

The correction `Q` is the `k`-th smallest relevant tail score (one-based ordering). If `k > m`, the implementation returns `+infinity` rather than choosing the largest observed score. Both tail scores and finite correction values may be negative; they are **not** clipped to zero.

Using the resulting lower and upper corrections, construct an inclusive prediction set with endpoints

\[
L(x)=\hat q_{\mathrm{lo}}(x)-Q_{\mathrm{lo}},\qquad
U(x)=\hat q_{\mathrm{hi}}(x)+Q_{\mathrm{hi}}.
\]

For a valid nonempty interval, a response is covered when `L(x) <= y <= U(x)`. If the final endpoints cross (`L > U`), the resulting set is empty; the implementation preserves this result rather than swapping endpoints. Such observations must be treated as **uncovered**. Endpoint subtraction `U-L` is not an ordinary nonnegative interval width for these empty sets.

## 3. Marginal versus group-conditional calibration

**Pooled/marginal:** Calculate each tail's correction using all calibration observations, without grouping. All test observations then use the same two corrections. This targets marginal coverage over the overall population under the applicable assumptions; it need not achieve the nominal level within every subgroup.

**Group-conditional:** Restrict calibration scores to observations with `A=a`, separately for each group `a in {0,1}`. Calculate both tail corrections within that group. A test observation with group `a` receives only its own group's corrections. Under appropriate exchangeability conditions within each group (and independent proper model fitting), this provides a groupwise marginal coverage guarantee over new observations from that group. It does **not** guarantee coverage conditional on every possible predictor value `X=x`.

The implementation requires both groups to be represented in group-conditional calibration; an absent group raises an error. A sufficiently small calibration group can yield `+infinity` corrections and hence unbounded intervals. This conservative behavior follows the selected quantile convention.

## 4. Implemented functions and input/output contract

### `conformal_quantile(scores, alpha_tail)`

- Accepts a nonempty one-dimensional array of finite numerical conformity scores and a tail miscoverage level strictly between 0 and 1.
- Sorts the scores, computes the finite-sample rank, and returns the selected correction or `+infinity` when the rank exceeds the available calibration sample size.
- Validates dimensionality, finite values, nonempty input, and miscoverage bounds.

### `calibrate(y_cal, lower_cal, upper_cal, group_cal=None, alpha=0.10, conditional=False)`

- Accepts equal-length one-dimensional finite numeric arrays for true calibration responses and initial lower/upper predictions; initial lower predictions must not exceed initial upper predictions.
- Calculates lower-tail and upper-tail conformity scores independently.
- With `conditional=False`, returns `{"conditional": False, "alpha": alpha, "lower": Q_lo, "upper": Q_hi}`.
- With `conditional=True`, requires aligned binary group labels `0/1` and at least one calibration observation per group; returns `{"conditional": True, "alpha": alpha, "groups": {0: {"lower": ..., "upper": ...}, 1: {...}}}`.

### `predict_intervals(lower_test, upper_test, group_test, corrections)`

- Accepts aligned one-dimensional finite lower and upper test predictions and the corrections from `calibrate()`.
- For conditional calibration, `group_test` must contain aligned `0/1` labels. For marginal calibration, pass `None`.
- Returns `(interval_lower, interval_upper)` as NumPy arrays **in the original input row order**.
- Preserves infinite corrections, negative corrections, and crossed output endpoints; it does not silently truncate, reorder, or replace them.

## 5. Numerical worked example

Suppose `m=20` calibration responses are `y_i = i`, for `i=1,...,20`, and the fitted mean predicts `mu_hat(x_i)=0` for each calibration observation. Use ordinary CP by passing the mean prediction as both initial endpoints. With `alpha=0.10`, each tail uses `alpha_tail=0.05` and

\[
k=\lceil(20+1)\times0.95\rceil=20.
\]

Lower-tail scores are `-1,-2,...,-20`, whose 20th smallest value is `-1`. Upper-tail scores are `1,2,...,20`, whose 20th smallest value is `20`. Thus

\[
Q_{\mathrm{lo}}=-1,\qquad Q_{\mathrm{hi}}=20.
\]

For a new mean prediction `mu_hat(x)=10`, the calibrated interval is

\[
[10-(-1),\ 10+20]=[11,30].
\]

This is a deliberately simple **arithmetic example**, not an empirical demonstration of 90% coverage.

## 6. Comparison with the authors' code

The repository's `nonconformist/nc.py` includes:

- `QuantileRegErrFunc`: symmetric CQR with a single maximum nonconformity score.
- `QuantileRegAsymmetricErrFunc`: separate lower- and upper-tail scores, corresponding to the selected two-tail formulation.

A reference-comparison unit test confirms that the independent module's correction thresholds agree with the authors' **asymmetric** implementation on a supplied example when the quantile rank lies within the calibration sample. This comparison is limited to the same mathematical formulation and test inputs; it is not a claim of equivalence with the symmetric CQR implementation or of full experimental reproduction.

**Documented difference for small samples:** the authors' asymmetric inverse routine clips an out-of-range index to the final observed calibration score, whereas our `conformal_quantile()` returns `+infinity` when `k > m`. A dedicated test confirms this distinction. The divergence affects very small groups and should be identified when comparing outputs or experiment results.

Existing `SyntaxWarning` messages about backslashes in mathematical docstrings of the authors' `nonconformist/nc.py` are unrelated to the correctness of our computed thresholds; the authors' code was not modified.

## 7. Validation completed

The contributor reported **37 locally passing tests**, followed by successful compilation/import checks. The tests cover:

- Finite-sample quantile ranking, unsorted scores, tied scores, and negative scores.
- Out-of-range quantile ranks yielding infinite corrections.
- Marginal and binary group-conditional thresholds, including group-specific counts and missing groups.
- Construction of CP and CQR intervals and preservation of test-row ordering.
- Invalid alpha, mismatched lengths, multidimensional inputs, nonfinite values, invalid group labels, and invalid initial lower/upper predictions.
- Negative corrections, crossed/empty output intervals, and inclusive interval boundaries.
- A numerical hand calculation and comparison with the authors' asymmetric CQR functions (including the small-sample difference).
- Permutation invariance of calibration thresholds.
- Fixed-seed, independent-calibration/test **sanity checks** for pooled coverage and for groupwise coverage with different Gaussian response scales.

The seeded coverage tests returned within the chosen diagnostic tolerances; they are **not** proofs of theoretical coverage, estimates of performance on MEPS, or replacements for Member 3's simulation experiments. Their specific conclusions are limited to their fixed distributions, model predictions, sample sizes, and random seeds. The later tests (beyond the originally uploaded 24-test file) were reported as passed locally; they were not included in the earlier uploaded copy of that file.

To rerun the local test suite from the repository root:

```powershell
python -m pytest tests/test_calibration.py -v
```

Optional smoke checks:

```powershell
python -m compileall -q independent_calibration
python -c "from independent_calibration.calibration import conformal_quantile, calibrate, predict_intervals; print('All imports successful')"
```

## 8. Statistical assumptions and limitations

1. **Exchangeability and proper fitting:** The familiar finite-sample conformal guarantee assumes exchangeability of the calibration observations and the future observation (globally for pooled calibration; within the target group for group-conditional calibration), with model fitting conducted separately from calibration. No deterministic unit test establishes that these assumptions hold in a real application.
2. **Guarantee versus empirical rate:** `1-alpha` is a probability guarantee under assumptions, not a promise that a particular finite test set will show exactly 90% coverage. Conditional-on-`X` coverage is not implied by groupwise marginal coverage.
3. **Finite group sizes:** When `ceil((m+1)*(1-alpha/2)) > m`, the relevant correction is infinite. This can produce unbounded intervals, especially for small minority groups.
4. **Empty sets:** Negative corrections can shrink initial intervals; when `L>U`, the prediction set is empty. Such cases have zero coverage for any real response, and width summaries must define a clear convention rather than treating a negative endpoint difference as a usable interval length.
5. **Model-free interface, not model training:** This module accepts predictions but does not fit models, preprocess datasets, or verify separation of training/calibration/test splits by itself. These responsibilities belong to the calling experiment code.
6. **Calibration variant:** Symmetric max-score CQR and the selected asymmetric two-tail CQR are distinct procedures. Cross-variant numerical comparisons must be labeled, not described as exact implementation matches.

## 9. Handoff for Member 3 and integration

Member 3 should use the authors' existing routines for mean or quantile model training, then pass the resulting **out-of-sample calibration predictions** to this module. Do not duplicate its conformity score or quantile calculations in the simulation runner.

Example using arrays already produced by a fitted model:

```python
from independent_calibration.calibration import calibrate, predict_intervals

# Arrays below are inputs provided by the experiment runner:
# y_cal, lower_cal, upper_cal, group_cal,
# lower_test, upper_test, group_test

corrections = calibrate(
    y_cal,
    lower_cal,
    upper_cal,
    group_cal=group_cal,
    alpha=0.10,
    conditional=True,
)

interval_lower, interval_upper = predict_intervals(
    lower_test,
    upper_test,
    group_test,
    corrections,
)
```

For **marginal** calibration, set `conditional=False` and pass `None` as `group_test`. For **CP**, use the fitted mean as both the lower and upper prediction arrays. For **CQR**, pass the fitted lower and upper quantiles. Always preserve the alignment of outcomes, predictions, and group labels.

The shared experiment runner should keep proper-training, calibration, and test sets disjoint, fit preprocessing on proper-training data only, record groupwise coverage and interval-width results, identify infinite/empty interval cases, and name the asymmetric calibration variant explicitly. Member 3 owns the controlled imbalance/noise simulations and 40-seed comparisons; those analyses are outside this module.

## 10. Reproducibility and contribution statement

The independent code covers conformity-score calculation, finite-sample tail quantiles, group-specific and pooled calibration, and interval construction. The authors' neural-network architectures and training code are reused externally and are **not** presented as original work. The calibration code and its tests are maintained separately so the existing MEPS benchmark reproduction remains unchanged.

**Reference:** Romano et al. (2020), *With Malice Toward None: Assessing Uncertainty via Equalized Coverage*, particularly the discussion of equalized coverage, CQR, and the accompanying implementation. Team plan: *Equalized Coverage Team Implementation Plan Updated*, November 23, 2026.
