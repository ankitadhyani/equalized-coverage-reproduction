# Equalized Coverage — Table 1 Reproduction

## 1. Project Overview

This project reproduces Table 1 from Romano et al. (2020), *With Malice Toward None: Assessing Uncertainty via Equalized Coverage*.

We use the authors' original implementation to evaluate whether conformal prediction methods achieve approximately 90% coverage across demographic groups.

The original `README.md` provides information about the authors' implementation. This document describes our reproduction experiments and results.

## 2. Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | MEPS 21 |
| Observations | 15,656 |
| Features | 139 |
| Demographic groups | Non-white (9,640), White (6,016) |
| Train/test split | 80% / 20% |
| Random seeds | 0–39 (40 randomized splits) |
| Target coverage | 90% |
| Model families | Neural network regression and quantile neural network |
| Conformal methods | Marginal, conditional joint, conditional groupwise |

Each random seed represents a randomized data split, not a bootstrap sample.

All six method configurations were evaluated across 40 seeds.

## 3. Results and Files

| File | Description |
|---|---|
| `datasets/meps_21_reg.csv` | Prepared MEPS 21 dataset |
| `results/results.csv` | Complete 40-seed experiment results |
| `results/reproduction/paper_table1.csv` | Published Table 1 values |
| `results/reproduction/table1_comparison.csv` | Published versus reproduced results |
| `results/reproduction/table1_reproduction_analysis.ipynb` | Analysis notebook with comparison tables |

The complete experiment results contain 751,680 observation-level records.

Each record contains the method, demographic group, seed, empirical coverage indicator, and prediction interval length.

## 4. Reproducing the Experiment

The experiments were executed using Python 3.11 and the authors' scripts, with minor compatibility adjustments.

From the repository root, activate a compatible Python environment and install the project dependencies.

Run:

```bash
python -u -m reproducible_experiments.all_equalized_coverage_experiments
```

**Important:** This command reruns the experiments and may append new records to `results/results.csv`. The completed 40-seed results are already provided, so rerunning is unnecessary for reviewing Table 1.

To review the results, open:

`results/reproduction/table1_reproduction_analysis.ipynb`

Run the notebook cells to display the comparison tables. The notebook uses the saved comparison CSV and does not retrain the models.

## 5. Main Findings

Our results closely reproduce the published Table 1.

- Maximum absolute coverage difference: approximately 0.245 percentage points.
- Maximum absolute average interval-length difference: approximately 0.0179.
- Marginal conformal prediction exhibits a coverage gap of approximately 4.99 percentage points between non-white and white groups.
- Group-conditional methods achieve coverage close to 90% for both groups.
- Conditional CQR with joint training produces shorter average intervals than conditional CQR with groupwise training for both groups.

These findings are descriptive. We have not conducted formal significance tests comparing the methods.

## 6. Implementation Notes

We retained the authors' experimental structure and made compatibility adjustments for the local Python environment, including updates for deprecated NumPy aliases, warning handling, random seed types, and optional dependencies.

The experiment launcher was configured to evaluate the MEPS 21 dataset using the neural network and quantile neural network methods across 40 random seeds.

## 7. Reference

Romano, Y., Barber, R. F., Sabatti, C., & Candès, E. (2020). *With Malice Toward None: Assessing Uncertainty via Equalized Coverage.* Harvard Data Science Review, 2(2).