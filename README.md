
# With Malice Toward None: Assessing Uncertainty via Equalized Coverage

## Project Overview

This project reproduces, independently validates, and extends the conformal prediction methods presented in Romano et al. (2020), *With Malice Toward None: Assessing Uncertainty via Equalized Coverage*.

The objective is to investigate whether prediction intervals achieve reliable coverage across demographic groups, rather than only across the overall population.

- **Course:** Statistical Learning for Data Science
- **Program:** MS in Data Science, Rutgers University
- **Semester:** Fall 2026

## 1. Project Objectives

The project consists of three integrated stages:

1. **Baseline / Author Implementation:** Reproduce Table 1 of the original paper using the MEPS 2016 dataset and the authors' implementation.
2. **Independent Calibration and Validation:** Independently implement and validate the conformal calibration and prediction-interval construction procedures.
3. **Synthetic Extension:** Evaluate the independent calibration implementation under controlled group imbalance and group-dependent noise.

## 2. Methods Evaluated

All six method configurations are evaluated at a nominal coverage level of 90%:

| Method | Model Training | Calibration |
|---|---|---|
| Marginal CP | Joint | Pooled |
| Conditional CP (joint) | Joint | Group-specific |
| Conditional CP (groupwise) | Group-specific | Group-specific |
| Marginal CQR | Joint | Pooled |
| Conditional CQR (joint) | Joint | Group-specific |
| Conditional CQR (groupwise) | Group-specific | Group-specific |

CP uses point predictions, while CQR uses estimated lower and upper conditional quantiles.

The independent calibration module implements asymmetric two-tail conformal corrections with finite-sample quantile adjustment.

## 3. Baseline Reproduction

The original experiments were reproduced using the MEPS 2016 (Panel 21) dataset.

- Observations: 15,656
- Features: 139
- Demographic groups: Non-White and White
- Random seeds: 40 (0–39)
- Development/test split: 80% / 20%
- Target coverage: 90%

### Key Findings

- Maximum absolute coverage discrepancy from the published results: approximately 0.245 percentage points.
- Maximum absolute average interval-width discrepancy: approximately 0.018.
- Marginal CP achieved 92.05% coverage for the Non-White group and 87.06% for the White group.
- Group-conditional methods brought both groups close to the nominal 90% coverage level.
- Joint model training produced shorter average intervals than groupwise training for the corresponding conditional methods.

Detailed documentation: [REPRODUCTION.md](REPRODUCTION.md)

## 4. Independent Calibration and Validation

An independent calibration module was developed to implement:

- Lower-tail and upper-tail conformity scores.
- Finite-sample conformal quantile selection.
- Marginal and group-conditional calibration.
- Prediction-interval construction.
- Handling of negative corrections and small calibration samples.
- Input validation and preservation of observation ordering.

The authors' neural-network training routines are reused. The independent implementation focuses on calibration and interval construction rather than model training.

Validation against the reference implementation on MEPS produced a maximum absolute endpoint difference of approximately 7.15e-7.

The independent implementation returns infinite corrections when the required conformal rank exceeds the calibration sample size. This differs from the authors' asymmetric implementation, which clips the rank to the largest available score.

Detailed documentation: [CALIBRATION_METHODS.md](independent_calibration/CALIBRATION_METHODS.md)

## 5. Synthetic Extension

The synthetic experiments use the independently implemented calibration module together with the authors' model-training routines.

### Experimental Design

| Parameter | Value |
|---|---|
| Observations per repetition | 15,656 |
| Predictors | 5 plus group indicator |
| Random repetitions | 40 |
| Proper training / calibration / testing | Approximately 40% / 40% / 20% |
| Target coverage | 90% |
| Quantile levels | 0.05 and 0.95 |
| Method configurations | 6 |
| Experimental scenarios | 6 |

### Experimental Scenarios

| Experiment | Group A=0 / A=1 | Noise SD (A=0, A=1) |
|---|---|---|
| Group imbalance | 50% / 50% | (1, 1) |
| Group imbalance | 20% / 80% | (1, 1) |
| Group imbalance | 5% / 95% | (1, 1) |
| Group-dependent noise | 50% / 50% | (1, 1) |
| Group-dependent noise | 50% / 50% | (1, 2) |
| Group-dependent noise | 50% / 50% | (1, 3) |

The balanced, equal-noise configuration serves as the common reference scenario for both experiments.

### Key Findings

Under severe group imbalance (5% / 95%):

| Method | Coverage A=0 | Coverage A=1 |
|---|---:|---:|
| Marginal CQR | 85.84% | 90.06% |
| Conditional CQR (joint) | 90.41% | 90.05% |

Under severe group-dependent noise (1, 3):

| Method | Coverage A=0 | Coverage A=1 |
|---|---:|---:|
| Marginal CP | 99.84% | 80.50% |
| Conditional CP (joint) | 89.98% | 90.21% |

Across the six scenarios, group-conditional methods achieved mean group coverage between approximately 89.73% and 90.53%.

The results demonstrate that:

- Marginal coverage can conceal substantial subgroup undercoverage.
- Group-conditional calibration improves coverage balance.
- Minority-group coverage exhibits greater variability under severe imbalance.
- Joint training can improve interval efficiency relative to groupwise training.
- Equalized coverage does not require equal prediction-interval widths.

Detailed documentation: [SYNTHETIC_EXPERIMENTS.md](SYNTHETIC_EXPERIMENTS.md)

## 6. Repository Structure

```text
.
├── README.md
├── AUTHORS_README.md
├── REPRODUCTION.md
├── SYNTHETIC_EXPERIMENTS.md
├── requirements.txt
├── datasets/
├── get_meps_data/
├── independent_calibration/
│   ├── calibration.py
│   └── CALIBRATION_METHODS.md
├── reproducible_experiments/
│   ├── all_equalized_coverage_experiments.py
│   └── synthetic_simulation.py
├── results/
│   ├── results.csv
│   ├── reproduction/
│   ├── synthetic/
│   └── synthetic_independent/
└── tests/
    ├── test_calibration.py
    └── test_synthetic_simulation.py
```

The repository also retains the authors' original modeling and conformal prediction components.


## 7. Environment and Execution

The baseline reproduction was executed using Python 3.11 with compatibility adjustments to the authors' implementation.

### Environment Setup

Create and activate a virtual environment from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the required project dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency file is scoped to the three project components:

- Baseline reproduction of Table 1 on MEPS 2016.
- Independent conformal calibration and validation.
- Synthetic extension using independent calibration.

The repository includes the authors' modified `nonconformist` implementation, so a separate installation is not required.

Dependencies for unrelated historical experiments, including quantile random forest methods, are outside the scope of this project.

R is additionally required if downloading the original MEPS data using the authors' data acquisition script.

The Python package versions are based on the environment used for development and testing. Installation in a fresh environment has not been independently validated.

Refer to [AUTHORS_README.md](AUTHORS_README.md) and [REPRODUCTION.md](REPRODUCTION.md) for additional environment and dataset preparation details.

### Baseline Reproduction

From the repository root:

```bash
python -u -m reproducible_experiments.all_equalized_coverage_experiments
```

This command may append records to the existing results file. The completed results are already provided, so rerunning is not required for reviewing the reproduction.

### Independent Calibration

Run the calibration tests:

```bash
python -m pytest tests/test_calibration.py -v
```

### Synthetic Experiments

```bash
python -m reproducible_experiments.synthetic_simulation
```

The simulation runner skips previously completed repetitions but regenerates summary tables and figures.

The final synthetic results use the independent calibration implementation and are stored in `results/synthetic_independent/`.

Refer to [SYNTHETIC_EXPERIMENTS.md](SYNTHETIC_EXPERIMENTS.md) for the experimental methodology, configuration, results, and limitations.

**Important:** Run experiments in a separate working copy when preserving the committed results. The saved outputs are sufficient for reviewing the completed experiments.


## 8. Results and Reproducibility

| Location | Description |
|---|---|
| `results/results.csv` | Complete baseline experiment results |
| `results/reproduction/` | Published-versus-reproduced comparisons and independent calibration validation |
| `results/synthetic/` | Earlier synthetic experiments using the authors' calibration implementation |
| `results/synthetic_independent/` | Final synthetic experiments using independent calibration |

The final independent synthetic results contain:

- 240 scenario–repetition combinations.
- 2,880 group-level result records.
- 36 scenario–method summary rows.
- 18 visualization files.
- A saved experimental configuration.

The `results/synthetic_independent/` directory is the primary source for the final synthetic extension findings.

## 9. Testing and Validation

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

At the experimental code-freeze commit `22d2f9b`, the local test suite reported:

```text
42 passed, 2 warnings
```

The tests cover calibration calculations, finite-sample behavior, interval construction, input validation, synthetic-data generation, data splitting, and selected saved-summary consistency checks.

The two warnings were non-blocking dependency deprecation warnings.

## 10. Limitations

- The conformal coverage guarantee depends on appropriate exchangeability assumptions and separation of model fitting from calibration.
- Group-conditional coverage does not imply coverage conditional on every individual predictor value.
- Empirical coverage can vary across repetitions, especially for small minority groups.
- The synthetic experiments investigate controlled imbalance and noise settings rather than every possible real-world distribution.
- Comparisons are descriptive; formal significance testing was not performed.
- Saved-result consistency and integration were checked, but the complete final synthetic experiments were not independently retrained during final validation.
- Passing unit and integration tests does not establish universal statistical validity.

## 11. Conclusion

The project reproduces the principal findings of the original paper, independently implements and validates its calibration methodology, and extends the analysis to controlled synthetic settings.

The results demonstrate the importance of evaluating uncertainty at the subgroup level. Group-conditional conformal calibration provides a practical approach to improving coverage fairness while accounting for differences in uncertainty across groups.


## 12. Reference and Acknowledgments

Romano, Y., Barber, R. F., Sabatti, C., & Candès, E. (2020). *With Malice Toward None: Assessing Uncertainty via Equalized Coverage.* Harvard Data Science Review, 2(2).

Original implementation: https://github.com/yromano/cqr

This project builds upon the authors' publicly available implementation. Their original documentation is preserved in [AUTHORS_README.md](AUTHORS_README.md).

Our contributions consist of the baseline reproduction, independent calibration and validation, synthetic extension, and associated analysis and testing.
