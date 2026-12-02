# Synthetic Extension — Equalized Coverage

## 1. Objective

The synthetic extension investigates the robustness of conformal prediction (CP) and conformalized quantile regression (CQR) under controlled group imbalance and group-dependent response noise. The objective is to evaluate whether group-conditional calibration maintains coverage close to the nominal 90% level across groups.

## 2. Implementation

The final synthetic experiments integrate the independent calibration module with the authors' existing neural-network training routines. All six method configurations use `calibrate()` and `predict_intervals()` from `independent_calibration/calibration.py`.

- Implementation identifier: `independent_asymmetric_two_tail_v1`
- Integration commit: `af1eeee`
- Experimental code-freeze commit: `22d2f9b`
- Final results directory: `results/synthetic_independent/`

The earlier results in `results/synthetic/` use the authors' calibration implementation and are retained for historical reference. They are not the source of the numerical findings below.

## 3. Synthetic Data Generation

Each repetition generates 15,656 observations with five numerical predictors and a binary group indicator A. The nonlinear response model is

$$y=f(X)+\sigma_A\epsilon,\qquad \epsilon\sim N(0,1),$$

where

$$f(X)=2\sin(\pi X_0)+X_1^2+0.5X_2+0.5X_3X_4.$$

The group-specific noise standard deviation is controlled by $\sigma_A$. This design allows group proportions and response uncertainty to be varied independently.

## 4. Experimental Configuration

| Parameter | Value |
|---|---|
| Sample size | 15,656 |
| Numerical predictors | 5 plus binary group indicator |
| Random repetitions | 40 |
| Proper training / calibration / testing | Approximately 40% / 40% / 20% |
| Target coverage | 90% |
| Alpha | 0.10 |
| Quantiles | 0.05, 0.95 |
| Epochs configured | 1,000 |
| Hidden size | 64 |
| Batch size | 64 |
| Learning rate | 0.0005 |
| Dropout | 0.1 |
| Weight decay | 0.000001 |

The development/test split is stratified by group. The development observations are subsequently divided into disjoint proper-training and calibration subsets. Feature standardization is fitted only on proper-training observations.

## 5. Experimental Scenarios

### 5.1 Group Imbalance

Noise standard deviations are held constant while group proportions vary.

| Scenario | A=0 | A=1 | Noise SD A=0 | Noise SD A=1 |
|---|---:|---:|---:|---:|
| group1_50pct | 50% | 50% | 1 | 1 |
| group1_80pct | 20% | 80% | 1 | 1 |
| group1_95pct | 5% | 95% | 1 | 1 |

### 5.2 Group-Dependent Noise

Group proportions are held constant while response noise increases for group A=1.

| Scenario | A=0 | A=1 | Noise SD A=0 | Noise SD A=1 |
|---|---:|---:|---:|---:|
| sigma0_1_sigma1_1 | 50% | 50% | 1 | 1 |
| sigma0_1_sigma1_2 | 50% | 50% | 1 | 2 |
| sigma0_1_sigma1_3 | 50% | 50% | 1 | 3 |

The balanced, equal-noise configuration is the common reference for both experiments, not an additional distinct experimental condition.

## 6. Methods Evaluated

| Method | Model Training | Calibration |
|---|---|---|
| Marginal CP | Joint | Pooled |
| Conditional CP (joint) | Joint | Group-specific |
| Conditional CP (groupwise) | Group-specific | Group-specific |
| Marginal CQR | Joint | Pooled |
| Conditional CQR (joint) | Joint | Group-specific |
| Conditional CQR (groupwise) | Group-specific | Group-specific |

For CP, the fitted point prediction is supplied as both initial endpoints. For CQR, the fitted lower and upper quantile predictions are supplied as initial endpoints. The independent calibration module calculates separate lower-tail and upper-tail corrections, each with miscoverage level 0.05. See [calibration methodology](independent_calibration/CALIBRATION_METHODS.md) for the finite-sample rank rule and interval construction.

## 7. Evaluation Metrics

- Mean empirical coverage and standard deviation of coverage across repetitions for each group.
- Mean finite prediction-interval width and its standard deviation for each group.
- Mean absolute coverage gap across repetitions.
- Absolute coverage gap between mean group coverages.
- Deviation from nominal coverage, group-specific test counts, and frequency of unbounded intervals.

The mean absolute coverage gap across repetitions and the absolute gap between mean group coverages are distinct metrics. The gaps reported in Section 8 are gaps between mean group coverages, expressed in percentage points (pp).

## 8. Results

All numerical results below were checked against `results/synthetic_independent/synthetic_table1_style_summary.csv` extracted directly from commit `22d2f9b`. Coverage is shown to two decimal places and mean finite widths to four decimal places. Coverage gaps are calculated from the higher-precision displayed source values before rounding.

### 8.1 Severe Group Imbalance (5% / 95%)

| Method | Coverage A=0 (%) | Coverage A=1 (%) | Mean Width A=0 | Mean Width A=1 |
|---|---:|---:|---:|---:|
| Marginal CP | 86.99 | 90.18 | 3.5092 | 3.5092 |
| Conditional CP (joint) | 90.32 | 90.02 | 3.9099 | 3.4898 |
| Conditional CP (groupwise) | 90.02 | 90.03 | 4.7687 | 3.4788 |
| Marginal CQR | 85.84 | 90.06 | 3.6529 | 3.6026 |
| Conditional CQR (joint) | 90.41 | 90.05 | 4.0415 | 3.5699 |
| Conditional CQR (groupwise) | 89.73 | 89.98 | 6.4054 | 3.5748 |

Key observations:

- Marginal CP and marginal CQR under-cover the minority group.
- Group-conditional calibration brings mean coverage for both groups close to 90%.
- Marginal CQR exhibits a gap between mean group coverages of approximately 4.21 pp. Conditional CQR with joint training reduces this gap to approximately 0.36 pp.
- Joint training produces shorter minority-group intervals than the corresponding groupwise methods.
- Minority-group coverage remains more variable across repetitions.

### 8.2 Severe Group-Dependent Noise (1, 3)

| Method | Coverage A=0 (%) | Coverage A=1 (%) | Mean Width A=0 | Mean Width A=1 |
|---|---:|---:|---:|---:|
| Marginal CP | 99.84 | 80.50 | 7.9402 | 7.9402 |
| Conditional CP (joint) | 89.98 | 90.21 | 3.6875 | 10.1636 |
| Conditional CP (groupwise) | 89.91 | 90.23 | 3.5524 | 10.2916 |
| Marginal CQR | 91.28 | 88.92 | 3.9430 | 9.9641 |
| Conditional CQR (joint) | 89.91 | 90.10 | 3.7944 | 10.3192 |
| Conditional CQR (groupwise) | 89.98 | 90.28 | 3.7809 | 10.7066 |

Key observations:

- Marginal CP substantially over-covers the lower-noise group and under-covers the higher-noise group.
- Its gap between mean group coverages is approximately 19.34 pp. Conditional CP with joint training reduces this gap to approximately 0.22 pp.
- Marginal CQR adapts better to heterogeneous noise than marginal CP in this experiment, but does not eliminate coverage imbalance.
- Group-conditional methods allocate wider intervals to the higher-noise group while maintaining mean coverage close to the target.

### 8.3 Overall Findings

Across all six scenarios, group-conditional methods achieve mean group coverage between approximately 89.73% and 90.53%.

The results support three principal conclusions:

1. Overall marginal coverage can conceal substantial subgroup undercoverage.
2. Group-conditional calibration improves coverage balance under group imbalance and heterogeneous noise.
3. Equalized coverage does not require equal interval widths.

Joint training is particularly useful under severe group imbalance in these experiments: it allows model fitting to benefit from observations across both groups while retaining group-specific calibration. These findings are descriptive and specific to the configurations considered. Complete results for all six scenarios are available in the saved summary CSV.


## 9. Execution Instructions

Follow the environment setup instructions in [README.md](README.md#7-environment-and-execution) and install the project dependencies using `requirements.txt`.

From the repository root, activate the configured Python environment and run:

```bash
python -m reproducible_experiments.synthetic_simulation
```

The runner skips previously saved scenario–repetition combinations and writes outputs to `results/synthetic_independent/`.

**Important:**

- Completed results are already provided; rerunning is unnecessary for reviewing the experiments.
- Even when completed repetitions are skipped, the runner regenerates summary tables and figures.
- Do not invoke the script with `--help` to inspect configuration: this launches the experiment workflow.
- Use a separate working copy when rerunning experiments to preserve the committed outputs.
- Installation of the project dependencies in a fresh environment has not been independently validated.


## 10. Results and Output Files

| Location | Description |
|---|---|
| `results/synthetic_independent/experiment_config.json` | Experimental configuration |
| `results/synthetic_independent/synthetic_results_by_repetition.csv` | Group-level results for individual repetitions |
| `results/synthetic_independent/synthetic_table1_style_summary.csv` | Aggregated scenario-method results |
| `results/synthetic_independent/*_coverage.png` | Group coverage visualizations |
| `results/synthetic_independent/*_coverage_gap.png` | Coverage gap visualizations |
| `results/synthetic_independent/*_width.png` | Interval width visualizations |

The completed experiment contains six scenario labels, 40 repetitions per scenario, six methods per repetition, and two groups per method: 240 scenario–repetition combinations, 2,880 group-level records, 36 aggregated scenario-method rows, and 18 figures.

## 11. Integration and Validation

The synthetic runner was reviewed to confirm that all six method configurations call the independent calibration and prediction-interval construction functions.

Validation included:

- Verification of the implementation identifier and scenario, repetition, method, and group combinations.
- Checks for duplicate result records, missing interval-width values, and unbounded intervals.
- Verification of selected aggregated coverage and coverage-gap metrics against the saved repetition-level results.
- Verification of data-splitting behavior and group-label alignment.
- Comparison of the documented coverage and width values against the frozen summary CSV.

Run the synthetic experiment tests using:

```bash
python -m pytest tests/test_synthetic_simulation.py -v
```

Run the complete project test suite using:

```bash
python -m pytest -q
```

At experimental code-freeze commit `22d2f9b`, the complete local test suite reported 42 passing tests and two non-blocking dependency deprecation warnings.

## 12. Limitations

- The synthetic data-generating process represents controlled settings rather than all possible real-world distributions.
- Coverage guarantees depend on applicable exchangeability assumptions and proper separation of fitting and calibration.
- Group-conditional coverage does not guarantee coverage conditional on every individual predictor value.
- Mean coverage close to 90% does not imply that every repetition achieves 90% coverage.
- Smaller minority-group calibration and test samples can increase variability.
- Very small calibration groups may produce infinite conformal corrections.
- No formal significance tests were conducted to compare the methods.
- Final validation checked integration and saved-result consistency but did not independently retrain all synthetic models. Automated summary consistency checks cover selected coverage and gap metrics, not every width statistic.
- Numerical endpoint agreement established on MEPS should not be interpreted as a separate endpoint-equivalence validation on synthetic data.

## 13. Related Documentation

- [Project overview](README.md)
- [Baseline reproduction](REPRODUCTION.md)
- [Independent calibration methodology](independent_calibration/CALIBRATION_METHODS.md)
- [Original authors' documentation](AUTHORS_README.md)

## 14. Reference

Romano, Y., Barber, R. F., Sabatti, C., & Candès, E. (2020). *With Malice Toward None: Assessing Uncertainty via Equalized Coverage.* Harvard Data Science Review, 2(2).

Original implementation: https://github.com/yromano/cqr
