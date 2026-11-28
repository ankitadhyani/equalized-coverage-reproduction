"""Controlled synthetic experiments for the equalized-coverage project.

Run from the repository root:
    python -m reproducible_experiments.synthetic_simulation

The six methods and neural-network adapters are reused from the project code.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cqr import helper
from nonconformist.nc import RegressorNc, SignErrorErrFunc, QuantileRegAsymmetricErrFunc


# Design choices required because the interim report does not specify these values.
N_SAMPLES = 15_656  # Match the MEPS sample size for scale comparability.
N_PREDICTORS = 5
N_REPETITIONS = 40
TEST_SIZE = 0.20
ALPHA = 0.10
QUANTILES = [0.05, 0.95]
HIDDEN_SIZE = 64
EPOCHS = 1000
LEARNING_RATE = 0.0005
BATCH_SIZE = 64
DROPOUT = 0.1
WEIGHT_DECAY = 1e-6
CV_TEST_RATIO = 0.1
CV_RANDOM_STATE = 1

# Fixed nonlinear regression function. A is deliberately not part of f(X);
# it is appended to the model input so models can use the group indicator.
def regression_function(x: np.ndarray) -> np.ndarray:
    return (
        2.0 * np.sin(np.pi * x[:, 0])
        + np.square(x[:, 1])
        + 0.5 * x[:, 2]
        + 0.5 * x[:, 3] * x[:, 4]
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_synthetic_data(
    seed: int,
    group_1_proportion: float,
    sigma_0: float,
    sigma_1: float,
    n_samples: int = N_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one fixed-size data set with exact group counts."""
    rng = np.random.default_rng(seed)
    n_group_1 = int(round(n_samples * group_1_proportion))
    a = np.zeros(n_samples, dtype=int)
    a[:n_group_1] = 1
    rng.shuffle(a)

    x_base = rng.normal(0.0, 1.0, size=(n_samples, N_PREDICTORS))
    mean = regression_function(x_base)
    sigma = np.where(a == 0, sigma_0, sigma_1)
    y = mean + sigma * rng.normal(size=n_samples)

    # Group label is the final predictor, matching the repository's
    # condition convention (condition checks the final feature).
    x = np.column_stack([x_base, a.astype(float)])
    return x.astype(np.float32), y.astype(np.float32), a


def group_condition(example) -> int:
    """Recover group A from the final, standardized input feature."""
    return int(example[0][-1] > 0)


def make_model(model_type: str, input_dim: int):
    common = dict(
        model=None,
        fit_params=None,
        in_shape=input_dim,
        hidden_size=HIDDEN_SIZE,
        learn_func=torch.optim.Adam,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        dropout=DROPOUT,
        lr=LEARNING_RATE,
        wd=WEIGHT_DECAY,
        test_ratio=CV_TEST_RATIO,
        random_state=CV_RANDOM_STATE,
    )
    if model_type == "cp":
        estimator = helper.MSENet_RegressorAdapter(**common)
        return RegressorNc(estimator, SignErrorErrFunc())
    if model_type == "cqr":
        estimator = helper.AllQNet_RegressorAdapter(
            **common,
            quantiles=QUANTILES,
            use_rearrangement=False,
        )
        return RegressorNc(estimator, QuantileRegAsymmetricErrFunc())
    raise ValueError("model_type must be 'cp' or 'cqr'")


def split_and_scale(x, y, a, seed):
    """One common 80/20 test split and 50/50 proper/calibration split."""
    indices = np.arange(len(y))
    dev_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=a,
    )

    rng = np.random.default_rng(seed + 10_000)
    perm = rng.permutation(len(dev_idx))
    half = len(dev_idx) // 2
    proper_local, cal_local = perm[:half], perm[half:2 * half]

    scaler = StandardScaler()
    scaler.fit(x[dev_idx[proper_local]])

    x_dev = scaler.transform(x[dev_idx]).astype(np.float32)
    x_test = scaler.transform(x[test_idx]).astype(np.float32)
    y_dev = y[dev_idx]
    y_test = y[test_idx]
    a_test = a[test_idx]

    return (
        x_dev, y_dev, x_test, y_test, a_test,
        proper_local, cal_local,
    )


def evaluate_by_group(y_test, lower, upper, a_test, scenario_type, scenario,
                      repetition, method):
    rows = []
    for group in (0, 1):
        mask = a_test == group
        n_group = int(mask.sum())
        lo = np.asarray(lower)[mask]
        hi = np.asarray(upper)[mask]
        yy = np.asarray(y_test)[mask]

        covered = (lo <= yy) & (yy <= hi)
        finite = np.isfinite(lo) & np.isfinite(hi)
        unbounded_count = int((~finite).sum())

        # Empty finite intervals have zero length, as specified in the report.
        finite_widths = np.maximum(0.0, hi[finite] - lo[finite])
        finite_mean_width = (
            float(np.mean(finite_widths)) if finite_widths.size else np.nan
        )
        overall_mean_width = (
            float("inf") if unbounded_count > 0 else finite_mean_width
        )

        rows.append({
            "scenario_type": scenario_type,
            "scenario": scenario,
            "repetition": repetition,
            "method": method,
            "group": group,
            "n_test": n_group,
            "coverage": float(np.mean(covered)) if n_group else np.nan,
            "finite_mean_width": finite_mean_width,
            "overall_mean_width": overall_mean_width,
            "finite_interval_count": int(finite.sum()),
            "unbounded_interval_count": unbounded_count,
        })
    return rows


METHODS = [
    "Marginal CP",
    "Conditional CP (joint)",
    "Conditional CP (groupwise)",
    "Marginal CQR",
    "Conditional CQR (joint)",
    "Conditional CQR (groupwise)",
]


def run_one_repetition(scenario_type, scenario, repetition,
                       group_1_proportion, sigma_0, sigma_1):
    set_seed(repetition)
    x, y, a = generate_synthetic_data(
        seed=repetition,
        group_1_proportion=group_1_proportion,
        sigma_0=sigma_0,
        sigma_1=sigma_1,
    )
    (x_dev, y_dev, x_test, y_test, a_test,
     idx_proper, idx_cal) = split_and_scale(x, y, a, repetition)

    results = []
    input_dim = x_dev.shape[1]

    # Mean-regression CP: pooled model with pooled calibration.
    nc = make_model("cp", input_dim)
    lo, hi = helper.run_icp(
        nc, x_dev, y_dev, x_test, idx_proper, idx_cal, ALPHA
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Marginal CP"
    )

    # Same pooled model-fitting design, but calibration is group-conditional.
    nc = make_model("cp", input_dim)
    lo, hi = helper.run_icp(
        nc, x_dev, y_dev, x_test, idx_proper, idx_cal,
        ALPHA, group_condition
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Conditional CP (joint)"
    )

    # Separate mean models and separate group calibration.
    cp_group_models = [make_model("cp", input_dim) for _ in (0, 1)]
    lo, hi = helper.run_icp_sep(
        cp_group_models, x_dev, y_dev, x_test, idx_proper,
        idx_cal, ALPHA, group_condition
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Conditional CP (groupwise)"
    )

    # Quantile-regression CQR: pooled model and pooled calibration.
    nc = make_model("cqr", input_dim)
    lo, hi = helper.run_icp(
        nc, x_dev, y_dev, x_test, idx_proper, idx_cal, ALPHA
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Marginal CQR"
    )

    # Pooled quantile model with group-conditional calibration.
    nc = make_model("cqr", input_dim)
    lo, hi = helper.run_icp(
        nc, x_dev, y_dev, x_test, idx_proper, idx_cal,
        ALPHA, group_condition
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Conditional CQR (joint)"
    )

    # Separate quantile models and separate group calibration.
    cqr_group_models = [make_model("cqr", input_dim) for _ in (0, 1)]
    lo, hi = helper.run_icp_sep(
        cqr_group_models, x_dev, y_dev, x_test, idx_proper,
        idx_cal, ALPHA, group_condition
    )
    results += evaluate_by_group(
        y_test, lo, hi, a_test, scenario_type, scenario,
        repetition, "Conditional CQR (groupwise)"
    )

    return results


def scenario_definitions():
    scenarios = []
    for proportion in (0.50, 0.80, 0.95):
        scenarios.append({
            "scenario_type": "group_imbalance",
            "scenario": f"group1_{int(proportion * 100)}pct",
            "group_1_proportion": proportion,
            "sigma_0": 1.0,
            "sigma_1": 1.0,
        })
    for sigma_1 in (1.0, 2.0, 3.0):
        scenarios.append({
            "scenario_type": "group_dependent_noise",
            "scenario": f"sigma0_1_sigma1_{int(sigma_1)}",
            "group_1_proportion": 0.50,
            "sigma_0": 1.0,
            "sigma_1": sigma_1,
        })
    return scenarios


def run_all_experiments(n_repetitions=N_REPETITIONS, output_dir="results/synthetic"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_rows = []
    scenarios = scenario_definitions()

    for scenario_config in scenarios:
        label = scenario_config["scenario"]
        print(f"\n=== {scenario_config['scenario_type']}: {label} ===", flush=True)
        for repetition in range(n_repetitions):
            print(f"Repetition {repetition + 1}/{n_repetitions}", flush=True)
            rows = run_one_repetition(
                repetition=repetition,
                **scenario_config,
            )
            all_rows.extend(rows)

            # Save incrementally so completed runs are not lost if interrupted.
            pd.DataFrame(all_rows).to_csv(
                output_path / "synthetic_results_by_repetition.csv",
                index=False,
            )

    raw = pd.DataFrame(all_rows)
    raw.to_csv(output_path / "synthetic_results_by_repetition.csv", index=False)

    summary = build_summary_table(raw)
    summary.to_csv(output_path / "synthetic_table1_style_summary.csv", index=False)

    create_plots(raw, output_path)
    return raw, summary


def build_summary_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repetitions; preserve finite widths and unbounded counts."""
    grouped = raw.groupby(
        ["scenario_type", "scenario", "method", "group"], dropna=False
    )
    agg = grouped.agg(
        mean_coverage=("coverage", "mean"),
        sd_coverage=("coverage", "std"),
        mean_finite_width=("finite_mean_width", "mean"),
        sd_finite_width=("finite_mean_width", "std"),
        mean_test_count=("n_test", "mean"),
        total_unbounded_intervals=("unbounded_interval_count", "sum"),
        repetitions_with_unbounded=("unbounded_interval_count",
                                    lambda s: int((s > 0).sum())),
    ).reset_index()

    wide = agg.pivot(
        index=["scenario_type", "scenario", "method"],
        columns="group",
    )
    wide.columns = [
        f"{metric}_A{group}" for metric, group in wide.columns
    ]
    wide = wide.reset_index()

    # Per-repetition absolute group gap and deviation from the 90% target.
    gap_rows = raw.pivot_table(
        index=["scenario_type", "scenario", "repetition", "method"],
        columns="group", values="coverage", aggfunc="mean"
    ).reset_index()
    gap_rows["absolute_gap"] = (gap_rows[0] - gap_rows[1]).abs()
    gap_summary = gap_rows.groupby(
        ["scenario_type", "scenario", "method"]
    )["absolute_gap"].agg(
        mean_absolute_coverage_gap="mean",
        sd_absolute_coverage_gap="std",
    ).reset_index()
    wide = wide.merge(
        gap_summary, on=["scenario_type", "scenario", "method"], how="left"
    )
    wide["absolute_coverage_gap_of_means"] = (
        wide["mean_coverage_A0"] - wide["mean_coverage_A1"]
    ).abs()
    wide["coverage_deviation_A0"] = (
        raw.assign(deviation=(raw["coverage"] - 0.90).abs())
        .query("group == 0")
        .groupby(["scenario_type", "scenario", "method"])["deviation"]
        .mean().reindex(pd.MultiIndex.from_frame(
            wide[["scenario_type", "scenario", "method"]]
        )).to_numpy()
    )
    wide["coverage_deviation_A1"] = (
        raw.assign(deviation=(raw["coverage"] - 0.90).abs())
        .query("group == 1")
        .groupby(["scenario_type", "scenario", "method"])["deviation"]
        .mean().reindex(pd.MultiIndex.from_frame(
            wide[["scenario_type", "scenario", "method"]]
        )).to_numpy()
    )
    wide["overall_width_A0"] = np.where(
        wide["total_unbounded_intervals_A0"] > 0,
        np.inf, wide["mean_finite_width_A0"]
    )
    wide["overall_width_A1"] = np.where(
        wide["total_unbounded_intervals_A1"] > 0,
        np.inf, wide["mean_finite_width_A1"]
    )

    # Present coverage, variability, deviations, and gaps in percentage points
    # to match the reporting convention used in the MEPS comparison table.
    for column in (
        "mean_coverage_A0", "sd_coverage_A0",
        "mean_coverage_A1", "sd_coverage_A1",
        "mean_absolute_coverage_gap", "sd_absolute_coverage_gap",
        "absolute_coverage_gap_of_means",
        "coverage_deviation_A0", "coverage_deviation_A1",
    ):
        if column in wide.columns:
            wide[column] = wide[column] * 100.0
    return wide


def create_plots(raw: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    plot_specs = [
        ("coverage", "Group coverage", "coverage", (0, 1)),
        ("finite_mean_width", "Mean finite interval width", "width", None),
    ]

    for scenario_type, scenario in raw[
        ["scenario_type", "scenario"]
    ].drop_duplicates().itertuples(index=False, name=None):
        subset = raw[
            (raw["scenario_type"] == scenario_type)
            & (raw["scenario"] == scenario)
        ]
        for metric, title, suffix, ylim in plot_specs:
            fig, ax = plt.subplots(figsize=(11, 6))
            for group in (0, 1):
                g = subset[subset["group"] == group]
                stats = g.groupby("method")[metric].mean().reindex(METHODS)
                ax.plot(METHODS, stats.values, marker="o", label=f"Group A={group}")
            ax.set_title(f"{title}: {scenario}")
            ax.set_ylabel("Coverage" if metric == "mean_coverage" else "Width")
            ax.set_xlabel("Method")
            if ylim:
                ax.set_ylim(*ylim)
                ax.axhline(0.90, linestyle="--", linewidth=1)
            ax.tick_params(axis="x", rotation=25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_path / f"{scenario}_{suffix}.png", dpi=160)
            plt.close(fig)

        gap = (
            subset.pivot_table(
                index="repetition", columns=["method", "group"],
                values="coverage", aggfunc="mean"
            )
        )
        gaps = {}
        for method in METHODS:
            if (method, 0) in gap.columns and (method, 1) in gap.columns:
                gaps[method] = (
                    gap[(method, 0)] - gap[(method, 1)]
                ).abs()
        fig, ax = plt.subplots(figsize=(11, 6))
        for method, values in gaps.items():
            ax.plot(values.index, values.values, alpha=0.7, label=method)
        ax.set_title(f"Absolute group coverage gap across repetitions: {scenario}")
        ax.set_xlabel("Repetition")
        ax.set_ylabel("Absolute coverage gap")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path / f"{scenario}_coverage_gap.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    run_all_experiments()
