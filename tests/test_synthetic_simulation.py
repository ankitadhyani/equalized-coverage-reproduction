import numpy as np
import pandas as pd

from reproducible_experiments.synthetic_simulation import (
    generate_synthetic_data,
    split_and_scale,
    scenario_definitions,
    build_summary_table,
)


def test_scenario_definitions():
    scenarios = scenario_definitions()
    assert len(scenarios) == 6
    assert len({s["scenario"] for s in scenarios}) == 6
    assert {s["group_1_proportion"] for s in scenarios} == {
        0.50, 0.80, 0.95
    }
    assert {s["sigma_1"] for s in scenarios} == {1.0, 2.0, 3.0}


def test_synthetic_data_generation():
    x, y, a = generate_synthetic_data(
        seed=0,
        group_1_proportion=0.95,
        sigma_0=1.0,
        sigma_1=3.0,
    )

    assert x.shape == (15656, 6)
    assert y.shape == (15656,)
    assert np.array_equal(a, x[:, -1].astype(int))
    assert np.sum(a == 0) == 783
    assert np.sum(a == 1) == 14873
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()


def test_split_and_group_labels():
    x, y, a = generate_synthetic_data(0, 0.95, 1.0, 3.0)
    xd, yd, ad, xt, yt, at, ip, ic = split_and_scale(x, y, a, 0)

    assert len(xd) == len(yd) == len(ad) == 12524
    assert len(xt) == len(yt) == len(at) == 3132
    assert len(ip) == len(ic) == 6262

    # Proper-training and calibration rows partition the development set.
    np.testing.assert_array_equal(
        np.sort(np.concatenate([ip, ic])),
        np.arange(len(yd)),
    )

    # Group labels remain aligned with the standardized group feature.
    np.testing.assert_array_equal((xd[:, -1] > 0).astype(int), ad)
    np.testing.assert_array_equal((xt[:, -1] > 0).astype(int), at)
    assert np.sum(at == 0) == 157
    assert np.sum(at == 1) == 2975

    assert np.isfinite(xd).all()
    assert np.isfinite(xt).all()


def test_saved_simulation_summary():
    raw = pd.read_csv(
        "results/synthetic/synthetic_results_by_repetition.csv"
    )
    saved = pd.read_csv(
        "results/synthetic/synthetic_table1_style_summary.csv"
    )
    recomputed = build_summary_table(raw)

    assert len(raw) == 2880
    assert len(saved) == 36

    keys = ["scenario_type", "scenario", "method"]
    merged = saved.merge(
        recomputed,
        on=keys,
        suffixes=("_saved", "_new"),
        validate="one_to_one",
    )
    assert len(merged) == 36

    for metric in (
        "mean_coverage_A0",
        "mean_coverage_A1",
        "mean_absolute_coverage_gap",
    ):
        np.testing.assert_allclose(
            merged[f"{metric}_saved"],
            merged[f"{metric}_new"],
            rtol=1e-10,
            atol=1e-10,
        )

def test_saved_independent_simulation_summary():
    raw = pd.read_csv(
        "results/synthetic_independent/synthetic_results_by_repetition.csv"
    )
    saved = pd.read_csv(
        "results/synthetic_independent/synthetic_table1_style_summary.csv"
    )
    recomputed = build_summary_table(raw)

    assert len(raw) == 2880
    assert len(saved) == 36
    assert set(raw["implementation"]) == {
        "independent_asymmetric_two_tail_v1"
    }

    keys = ["scenario_type", "scenario", "method"]
    merged = saved.merge(
        recomputed,
        on=keys,
        suffixes=("_saved", "_new"),
        validate="one_to_one",
    )
    assert len(merged) == 36

    for metric in (
        "mean_coverage_A0",
        "mean_coverage_A1",
        "mean_absolute_coverage_gap",
    ):
        np.testing.assert_allclose(
            merged[f"{metric}_saved"],
            merged[f"{metric}_new"],
            rtol=1e-10,
            atol=1e-10,
        )
