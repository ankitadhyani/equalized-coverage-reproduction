"""Synthetic equalized-coverage experiments using independent calibration.

Run from the repository root:
    python -m reproducible_experiments.synthetic_simulation

This version preserves the original six methods, six scenarios, 40 repetitions,
data split, neural-network architecture, and training hyperparameters.

New outputs are written to results/synthetic_independent/ so the previous
authors-helper results are not overwritten. Completed repetitions are saved
incrementally and skipped on a subsequent run.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cqr import helper
from nonconformist.icp import IcpRegressor
from nonconformist.nc import (
    RegressorNc,
    SignErrorErrFunc,
    QuantileRegAsymmetricErrFunc,
)
from independent_calibration.calibration import calibrate, predict_intervals


# ---------------------------------------------------------------------------
# Experiment design: intentionally unchanged from the original script.
# ---------------------------------------------------------------------------
N_SAMPLES = 15_656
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

DEFAULT_OUTPUT_DIR = "results/synthetic_independent"
IMPLEMENTATION = "independent_asymmetric_two_tail_v1"

METHODS = [
    "Marginal CP",
    "Conditional CP (joint)",
    "Conditional CP (groupwise)",
    "Marginal CQR",
    "Conditional CQR (joint)",
    "Conditional CQR (groupwise)",
]


def regression_function(x: np.ndarray) -> np.ndarray:
    """Fixed nonlinear signal; group A is not part of the true regression."""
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

    # Group label is the final feature so the fitted model can use it.
    x = np.column_stack([x_base, a.astype(float)])
    return x.astype(np.float32), y.astype(np.float32), a


def make_icp(model_type: str, input_dim: int) -> IcpRegressor:
    """Create the authors' base neural-network adapter without author calibration."""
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
        adapter = helper.MSENet_RegressorAdapter(**common)
        error_function = SignErrorErrFunc()
    elif model_type == "cqr":
        adapter = helper.AllQNet_RegressorAdapter(
            **common,
            quantiles=QUANTILES,
            use_rearrangement=False,
        )
        error_function = QuantileRegAsymmetricErrFunc()
    else:
        raise ValueError("model_type must be 'cp' or 'cqr'")

    # IcpRegressor supplies the repository's established fit/predict interface.
    # We intentionally do not call .calibrate() or .predict() on this object.
    return IcpRegressor(RegressorNc(adapter, error_function))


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
    a_dev = a[dev_idx]
    a_test = a[test_idx]

    return (
        x_dev, y_dev, a_dev,
        x_test, y_test, a_test,
        proper_local, cal_local,
    )


def prediction_endpoints(model, x, model_type):
    """Return 1-D initial lower/upper endpoints from a fitted base model."""
    raw = np.asarray(model.predict(x))
    if model_type == "cp":
        mu = np.squeeze(raw)
        if mu.ndim == 0:
            mu = mu.reshape(1)
        if mu.ndim != 1:
            raise ValueError(f"Unexpected CP prediction shape: {raw.shape}")
        return mu.astype(float), mu.astype(float)

    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"Unexpected CQR prediction shape: {raw.shape}")
    lower = raw[:, 0].astype(float)
    upper = raw[:, -1].astype(float)
    if np.any(lower > upper):
        raise ValueError("CQR model returned lower endpoints above upper endpoints.")
    return lower, upper


def fit_pooled_model(model_type, input_dim, x_dev, y_dev, idx_proper):
    """Fit one model on all proper-training observations."""
    icp = make_icp(model_type, input_dim)
    icp.fit(x_dev[idx_proper], y_dev[idx_proper])
    return icp.nc_function.model


def fit_groupwise_models(model_type, input_dim, x_dev, y_dev, a_dev, idx_proper):
    """Fit one model per group, using only that group's proper-training rows."""
    models = {}
    for group in (0, 1):
        rows = idx_proper[a_dev[idx_proper] == group]
        if rows.size == 0:
            raise ValueError(f"No proper-training observations for group {group}.")
        icp = make_icp(model_type, input_dim)
        icp.fit(x_dev[rows], y_dev[rows])
        models[group] = icp.nc_function.model
    return models


def predict_groupwise(models, x, a, model_type):
    """Predict each observation using the model trained for its group."""
    lower = np.empty(len(x), dtype=float)
    upper = np.empty(len(x), dtype=float)
    for group in (0, 1):
        mask = a == group
        if not np.any(mask):
            continue
        lo, hi = prediction_endpoints(models[group], x[mask], model_type)
        lower[mask] = lo
        upper[mask] = hi
    return lower, upper


def run_independent_method(
    method,
    model_type,
    conditional,
    groupwise,
    x_dev,
    y_dev,
    a_dev,
    x_test,
    a_test,
    idx_proper,
    idx_cal,
    input_dim,
):
    """Fit the appropriate base model(s), calibrate independently, and predict."""
    if groupwise:
        models = fit_groupwise_models(
            model_type, input_dim, x_dev, y_dev, a_dev, idx_proper
        )
        cal_lower, cal_upper = predict_groupwise(
            models, x_dev[idx_cal], a_dev[idx_cal], model_type
        )
        test_lower, test_upper = predict_groupwise(
            models, x_test, a_test, model_type
        )
    else:
        model = fit_pooled_model(
            model_type, input_dim, x_dev, y_dev, idx_proper
        )
        cal_lower, cal_upper = prediction_endpoints(
            model, x_dev[idx_cal], model_type
        )
        test_lower, test_upper = prediction_endpoints(
            model, x_test, model_type
        )

    # Marginal methods pool all calibration observations.
    # Both joint and groupwise conditional methods calibrate within A=0/1.
    corrections = calibrate(
        y_cal=y_dev[idx_cal],
        lower_cal=cal_lower,
        upper_cal=cal_upper,
        group_cal=a_dev[idx_cal] if conditional else None,
        alpha=ALPHA,
        conditional=conditional,
    )
    lower, upper = predict_intervals(
        lower_test=test_lower,
        upper_test=test_upper,
        group_test=a_test if conditional else None,
        corrections=corrections,
    )
    return lower, upper, corrections


def evaluate_by_group(
    y_test, lower, upper, a_test, scenario_type, scenario, repetition, method
):
    rows = []
    for group in (0, 1):
        mask = a_test == group
        n_group = int(mask.sum())
        if n_group == 0:
            raise ValueError(f"No test observations for group {group}.")

        lo = np.asarray(lower)[mask]
        hi = np.asarray(upper)[mask]
        yy = np.asarray(y_test)[mask]

        covered = (lo <= yy) & (yy <= hi)
        finite = np.isfinite(lo) & np.isfinite(hi)
        unbounded_count = int((~finite).sum())
        finite_widths = np.maximum(0.0, hi[finite] - lo[finite])
        finite_mean_width = (
            float(np.mean(finite_widths)) if finite_widths.size else np.nan
        )
        overall_mean_width = (
            float("inf") if unbounded_count > 0 else finite_mean_width
        )

        rows.append({
            "implementation": IMPLEMENTATION,
            "scenario_type": scenario_type,
            "scenario": scenario,
            "repetition": repetition,
            "method": method,
            "group": group,
            "n_test": n_group,
            "coverage": float(np.mean(covered)),
            "finite_mean_width": finite_mean_width,
            "overall_mean_width": overall_mean_width,
            "finite_interval_count": int(finite.sum()),
            "unbounded_interval_count": unbounded_count,
        })
    return rows


def run_one_repetition(
    scenario_type,
    scenario,
    repetition,
    group_1_proportion,
    sigma_0,
    sigma_1,
):
    set_seed(repetition)
    x, y, a = generate_synthetic_data(
        seed=repetition,
        group_1_proportion=group_1_proportion,
        sigma_0=sigma_0,
        sigma_1=sigma_1,
    )
    (
        x_dev, y_dev, a_dev,
        x_test, y_test, a_test,
        idx_proper, idx_cal,
    ) = split_and_scale(x, y, a, repetition)

    input_dim = x_dev.shape[1]
    results = []

    # Preserve the original order of the six method configurations.
    method_specs = [
        ("Marginal CP", "cp", False, False),
        ("Conditional CP (joint)", "cp", True, False),
        ("Conditional CP (groupwise)", "cp", True, True),
        ("Marginal CQR", "cqr", False, False),
        ("Conditional CQR (joint)", "cqr", True, False),
        ("Conditional CQR (groupwise)", "cqr", True, True),
    ]

    for method, model_type, conditional, groupwise in method_specs:
        print(f"  {method}", flush=True)
        lower, upper, _ = run_independent_method(
            method=method,
            model_type=model_type,
            conditional=conditional,
            groupwise=groupwise,
            x_dev=x_dev,
            y_dev=y_dev,
            a_dev=a_dev,
            x_test=x_test,
            a_test=a_test,
            idx_proper=idx_proper,
            idx_cal=idx_cal,
            input_dim=input_dim,
        )
        results.extend(evaluate_by_group(
            y_test, lower, upper, a_test,
            scenario_type, scenario, repetition, method,
        ))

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


def _expected_keys(n_repetitions):
    return {
        (s["scenario_type"], s["scenario"], rep)
        for s in scenario_definitions()
        for rep in range(n_repetitions)
    }


def run_all_experiments(
    n_repetitions=N_REPETITIONS,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Run or resume experiments, saving each completed repetition."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    raw_path = output_path / "synthetic_results_by_repetition.csv"

    config = {
        "implementation": IMPLEMENTATION,
        "n_samples": N_SAMPLES,
        "n_predictors": N_PREDICTORS,
        "n_repetitions": n_repetitions,
        "test_size": TEST_SIZE,
        "alpha": ALPHA,
        "quantiles": QUANTILES,
        "epochs": EPOCHS,
        "hidden_size": HIDDEN_SIZE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "scenarios": scenario_definitions(),
        "methods": METHODS,
    }
    config_path = output_path / "experiment_config.json"
    if config_path.exists():
        old_config = json.loads(config_path.read_text())
        if old_config != config:
            raise RuntimeError(
                "Existing output configuration differs from this run. "
                "Use a new output_dir rather than mixing experiment designs."
            )
    else:
        config_path.write_text(json.dumps(config, indent=2))

    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        if "implementation" not in raw.columns or not raw["implementation"].eq(IMPLEMENTATION).all():
            raise RuntimeError(
                f"{raw_path} does not contain only {IMPLEMENTATION} results. "
                "Move it aside or choose a new output_dir."
            )
        completed = set(
            raw[["scenario_type", "scenario", "repetition"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
    else:
        raw = pd.DataFrame()
        completed = set()

    expected = _expected_keys(n_repetitions)
    unexpected = completed - expected
    if unexpected:
        raise RuntimeError(
            f"Output contains repetitions outside this configuration: {sorted(unexpected)[:5]}"
        )

    for scenario_config in scenario_definitions():
        scenario_type = scenario_config["scenario_type"]
        scenario = scenario_config["scenario"]
        print(f"\n=== {scenario_type}: {scenario} ===", flush=True)

        for repetition in range(n_repetitions):
            key = (scenario_type, scenario, repetition)
            if key in completed:
                print(
                    f"Repetition {repetition + 1}/{n_repetitions}: already saved; skipping",
                    flush=True,
                )
                continue

            print(f"Repetition {repetition + 1}/{n_repetitions}", flush=True)
            rows = run_one_repetition(
                repetition=repetition,
                **scenario_config,
            )
            new_rows = pd.DataFrame(rows)
            write_header = not raw_path.exists()
            new_rows.to_csv(
                raw_path,
                mode="a",
                header=write_header,
                index=False,
            )
            raw = pd.concat([raw, new_rows], ignore_index=True)
            completed.add(key)
            print(f"Saved completed repetition: {key}", flush=True)

    # Final completeness and structure checks before summaries/plots.
    raw = pd.read_csv(raw_path)
    expected_row_count = n_repetitions * len(scenario_definitions()) * len(METHODS) * 2
    if len(raw) != expected_row_count:
        raise RuntimeError(
            f"Expected {expected_row_count} method/group rows, found {len(raw)}."
        )
    if raw.duplicated(
        ["scenario_type", "scenario", "repetition", "method", "group"]
    ).any():
        raise RuntimeError("Duplicate scenario/repetition/method/group rows found.")

    expected_method_set = set(METHODS)
    if set(raw["method"]) != expected_method_set:
        raise RuntimeError("One or more expected methods are missing.")
    if set(raw["group"]) != {0, 1}:
        raise RuntimeError("Expected both groups 0 and 1 in the results.")

    summary = build_summary_table(raw)
    summary.to_csv(
        output_path / "synthetic_table1_style_summary.csv", index=False
    )
    create_plots(raw, output_path)
    print(f"\nCompleted rows: {len(raw)}", flush=True)
    print(f"Summary rows: {len(summary)}", flush=True)
    print(f"Outputs: {output_path.resolve()}", flush=True)
    return raw, summary


def build_summary_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repetitions; preserve finite widths and unbounded counts."""
    grouped = raw.groupby(
        ["scenario_type", "scenario", "method", "group"], dropna=False
    )
    agg = grouped.agg(
        repetitions_observed=("repetition", "nunique"),
        mean_coverage=("coverage", "mean"),
        sd_coverage=("coverage", "std"),
        mean_finite_width=("finite_mean_width", "mean"),
        sd_finite_width=("finite_mean_width", "std"),
        mean_test_count=("n_test", "mean"),
        total_unbounded_intervals=("unbounded_interval_count", "sum"),
        repetitions_with_unbounded=(
            "unbounded_interval_count", lambda s: int((s > 0).sum())
        ),
    ).reset_index()

    wide = agg.pivot(
        index=["scenario_type", "scenario", "method"],
        columns="group",
    )
    wide.columns = [
        f"{metric}_A{group}" for metric, group in wide.columns
    ]
    wide = wide.reset_index()

    gap_rows = raw.pivot_table(
        index=["scenario_type", "scenario", "repetition", "method"],
        columns="group",
        values="coverage",
        aggfunc="mean",
    ).reset_index()
    gap_rows["absolute_gap"] = (gap_rows[0] - gap_rows[1]).abs()
    gap_summary = gap_rows.groupby(
        ["scenario_type", "scenario", "method"]
    )["absolute_gap"].agg(
        mean_absolute_coverage_gap="mean",
        sd_absolute_coverage_gap="std",
    ).reset_index()
    wide = wide.merge(
        gap_summary,
        on=["scenario_type", "scenario", "method"],
        how="left",
    )
    wide["absolute_coverage_gap_of_means"] = (
        wide["mean_coverage_A0"] - wide["mean_coverage_A1"]
    ).abs()

    for group in (0, 1):
        deviation = raw.loc[raw["group"] == group].assign(
            deviation=lambda d: (d["coverage"] - (1 - ALPHA)).abs()
        ).groupby(
            ["scenario_type", "scenario", "method"]
        )["deviation"].mean()
        keys = pd.MultiIndex.from_frame(
            wide[["scenario_type", "scenario", "method"]]
        )
        wide[f"coverage_deviation_A{group}"] = deviation.reindex(keys).to_numpy()
        wide[f"overall_width_A{group}"] = np.where(
            wide[f"total_unbounded_intervals_A{group}"] > 0,
            np.inf,
            wide[f"mean_finite_width_A{group}"],
        )

    # Coverage and coverage-gap quantities are reported in percentage points.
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
                ax.plot(
                    METHODS, stats.values, marker="o",
                    label=f"Group A={group}",
                )
            ax.set_title(f"{title}: {scenario}")
            ax.set_ylabel("Coverage" if metric == "coverage" else "Width")
            ax.set_xlabel("Method")
            if ylim:
                ax.set_ylim(*ylim)
                ax.axhline(1 - ALPHA, linestyle="--", linewidth=1)
            ax.tick_params(axis="x", rotation=25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_path / f"{scenario}_{suffix}.png", dpi=160)
            plt.close(fig)

        gap = subset.pivot_table(
            index="repetition",
            columns=["method", "group"],
            values="coverage",
            aggfunc="mean",
        )
        fig, ax = plt.subplots(figsize=(11, 6))
        for method in METHODS:
            if (method, 0) in gap.columns and (method, 1) in gap.columns:
                values = (gap[(method, 0)] - gap[(method, 1)]).abs()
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
