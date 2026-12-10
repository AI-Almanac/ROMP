"""Statistical invariants and output tests for reliability calibration, overall CSVs, and run metadata."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from momp.graphics.reliability import plot_reliability_diagram
from momp.io.output import save_reliability_results, save_run_metadata, save_score_results
from momp.stats.onset_rule import resolve_rule
from momp.stats.score import calculate_brier_score, compute_reliability_table


def _make_pairs(probs, obs, *, total_members=10, bin_start=1, bin_end=5):
    n = len(probs)
    return pd.DataFrame({
        "init_time": pd.date_range("2020-05-01", periods=n, freq="D"),
        "lat": np.full(n, 10.0),
        "lon": np.full(n, 40.0),
        "bin_start": np.full(n, bin_start),
        "bin_end": np.full(n, bin_end),
        "bin_index": np.zeros(n, dtype=int),
        "bin_label": [f"Days {bin_start}-{bin_end}"] * n,
        "predicted_prob": np.asarray(probs, dtype=float),
        "observed_onset": np.asarray(obs, dtype=int),
        "total_members": np.full(n, total_members, dtype=int),
    })


def test_bin_edge_inclusivity():
    """Bin 0 is closed [0.0, 0.1]; bins 1..9 are half-open (edge_i, edge_{i+1}]."""
    df = _make_pairs(
        probs=[0.0, 0.1, 0.1001, 0.2, 0.5, 0.9, 1.0],
        obs=[0, 1, 0, 1, 1, 0, 1],
    )
    tbl = compute_reliability_table(df, extract_bins=False)

    assert list(tbl.columns) == [
        "Bin_Range",
        "Bin_Lower",
        "Bin_Upper",
        "N_Forecasts",
        "Mean_Forecast_Prob",
        "Observed_Frequency",
        "Frequency",
        "Error_Bar",
    ]
    assert len(tbl) == 10
    # 0.0 and 0.1 both fall in bin 0
    assert tbl.loc[0, "Bin_Range"] == "0.0-0.1"
    assert tbl.loc[0, "N_Forecasts"] == 2
    assert tbl.loc[0, "Mean_Forecast_Prob"] == pytest.approx(0.05)
    assert tbl.loc[0, "Observed_Frequency"] == pytest.approx(0.5)
    # 0.1001 and 0.2 both fall in bin 1 (0.1, 0.2]
    assert tbl.loc[1, "N_Forecasts"] == 2
    assert tbl.loc[1, "Mean_Forecast_Prob"] == pytest.approx((0.1001 + 0.2) / 2.0)
    # 0.5 falls in bin 4 (0.4, 0.5]
    assert tbl.loc[4, "N_Forecasts"] == 1
    assert tbl.loc[4, "Mean_Forecast_Prob"] == pytest.approx(0.5)
    # 0.9 falls in bin 8 (0.8, 0.9]
    assert tbl.loc[8, "N_Forecasts"] == 1
    # 1.0 falls in bin 9 (0.9, 1.0]
    assert tbl.loc[9, "Bin_Range"] == "0.9-1.0"
    assert tbl.loc[9, "N_Forecasts"] == 1
    assert tbl.loc[9, "Mean_Forecast_Prob"] == pytest.approx(1.0)
    # Empty bins have 0 count, 0.0 frequency, and NaN stats
    for idx in (2, 3, 5, 6, 7):
        assert tbl.loc[idx, "N_Forecasts"] == 0
        assert tbl.loc[idx, "Frequency"] == 0.0
        assert np.isnan(tbl.loc[idx, "Mean_Forecast_Prob"])
        assert np.isnan(tbl.loc[idx, "Observed_Frequency"])
        assert np.isnan(tbl.loc[idx, "Error_Bar"])


def test_conservation_invariants():
    rng = np.random.default_rng(12345)
    n = 1000
    probs = rng.choice(np.linspace(0.0, 1.0, 21), size=n)
    obs = (rng.random(n) < probs).astype(int)
    df = _make_pairs(probs, obs, total_members=20)

    tbl = compute_reliability_table(df, extract_bins=False)

    assert int(tbl["N_Forecasts"].sum()) == n
    assert tbl["Frequency"].sum() == pytest.approx(1.0, abs=1e-12)

    populated = tbl["N_Forecasts"] > 0
    weighted_obs = (tbl.loc[populated, "Frequency"] * tbl.loc[populated, "Observed_Frequency"]).sum()
    weighted_prob = (tbl.loc[populated, "Frequency"] * tbl.loc[populated, "Mean_Forecast_Prob"]).sum()
    assert weighted_obs == pytest.approx(obs.mean(), abs=1e-12)
    assert weighted_prob == pytest.approx(probs.mean(), abs=1e-12)


def test_murphy_1973_brier_score_decomposition_exact():
    """When each bin holds one discrete forecast probability, BS == REL - RES + UNC exactly."""
    rng = np.random.default_rng(7)
    n = 2000
    # 10 discrete probabilities, one per bin: 0.05, 0.15, ..., 0.95
    centers = np.linspace(0.05, 0.95, 10)
    probs = rng.choice(centers, size=n)
    # Imperfectly calibrated outcomes so REL > 0 and RES > 0
    true_p = np.clip(0.8 * probs + 0.1, 0.0, 1.0)
    obs = (rng.random(n) < true_p).astype(int)
    df = _make_pairs(probs, obs, total_members=20)

    bs = calculate_brier_score(df.copy())["brier_score"]
    tbl = compute_reliability_table(df, extract_bins=False)

    populated = tbl["N_Forecasts"] > 0
    f_k = tbl.loc[populated, "Frequency"].to_numpy()
    p_k = tbl.loc[populated, "Mean_Forecast_Prob"].to_numpy()
    o_k = tbl.loc[populated, "Observed_Frequency"].to_numpy()
    y_bar = float(np.mean(obs))

    rel = float(np.sum(f_k * (p_k - o_k) ** 2))
    res = float(np.sum(f_k * (o_k - y_bar) ** 2))
    unc = y_bar * (1.0 - y_bar)

    assert rel > 0.0
    assert res > 0.0
    assert bs == pytest.approx(rel - res + unc, abs=1e-12)


def test_murphy_decomposition_with_within_bin_variance():
    """For general multi-valued probabilities within bins (e.g. 11 members), generalized identity holds exactly."""
    rng = np.random.default_rng(42)
    n = 1500
    probs = rng.integers(0, 12, size=n) / 11.0
    obs = (rng.random(n) < np.clip(0.6 * probs + 0.2, 0.0, 1.0)).astype(int)
    df = _make_pairs(probs, obs, total_members=11)

    bs = calculate_brier_score(df.copy())["brier_score"]
    tbl = compute_reliability_table(df, extract_bins=False)

    y_bar = float(np.mean(obs))
    rel = 0.0
    res = 0.0
    within_bin = 0.0
    for i, row in tbl.iterrows():
        if row["N_Forecasts"] == 0:
            continue
        f_k = row["Frequency"]
        p_k = row["Mean_Forecast_Prob"]
        o_k = row["Observed_Frequency"]
        rel += f_k * (p_k - o_k) ** 2
        res += f_k * (o_k - y_bar) ** 2
        if i == 0:
            mask = (probs >= row["Bin_Lower"]) & (probs <= row["Bin_Upper"])
        else:
            mask = (probs > row["Bin_Lower"]) & (probs <= row["Bin_Upper"])
        p_in = probs[mask]
        y_in = obs[mask]
        within_bin += float(np.sum((p_in - p_k) ** 2 - 2.0 * (y_in - o_k) * (p_in - p_k))) / n

    unc = y_bar * (1.0 - y_bar)
    assert bs == pytest.approx(rel - res + unc + within_bin, abs=1e-12)


def test_empty_dataframe_no_zero_division():
    empty = pd.DataFrame(columns=["predicted_prob", "observed_onset", "bin_start", "bin_end"])
    tbl = compute_reliability_table(empty, day_bins=((1, 5),), extract_bins=True)

    assert len(tbl) == 10
    assert (tbl["N_Forecasts"] == 0).all()
    assert (tbl["Frequency"] == 0.0).all()
    assert tbl["Mean_Forecast_Prob"].isna().all()
    assert tbl["Observed_Frequency"].isna().all()
    assert tbl["Error_Bar"].isna().all()

    # Completely empty DataFrame without columns also works with extract_bins=False
    tbl2 = compute_reliability_table(pd.DataFrame(), extract_bins=False)
    assert (tbl2["N_Forecasts"] == 0).all()


def test_nan_and_non_finite_rows_filtered_before_binning():
    clean = _make_pairs(probs=[0.05, 0.25, 0.75, 0.95], obs=[0, 1, 1, 1])
    dirty = pd.concat(
        [
            clean,
            pd.DataFrame({
                "init_time": pd.date_range("2020-06-01", periods=3, freq="D"),
                "lat": [10.0, 10.0, 10.0],
                "lon": [40.0, 40.0, 40.0],
                "bin_start": [1, 1, 1],
                "bin_end": [5, 5, 5],
                "bin_index": [0, 0, 0],
                "bin_label": ["Days 1-5"] * 3,
                "predicted_prob": [np.nan, 0.25, np.inf],
                "observed_onset": [1.0, np.nan, 0.0],
                "total_members": [10, 10, 10],
            }),
        ],
        ignore_index=True,
    )

    expected = compute_reliability_table(clean, extract_bins=False)
    actual = compute_reliability_table(dirty, extract_bins=False)

    pdt.assert_frame_equal(actual, expected)
    assert int(actual["N_Forecasts"].sum()) == 4
    assert actual["Frequency"].sum() == pytest.approx(1.0, abs=1e-12)
    populated = actual["N_Forecasts"] > 0
    assert np.isfinite(actual.loc[populated, "Observed_Frequency"]).all()
    assert np.isfinite(actual.loc[populated, "Error_Bar"]).all()

    all_nan = pd.DataFrame({"predicted_prob": [np.nan, 0.5], "observed_onset": [1.0, np.nan]})
    tbl_nan = compute_reliability_table(all_nan, extract_bins=False)
    assert (tbl_nan["N_Forecasts"] == 0).all()
    assert (tbl_nan["Frequency"] == 0.0).all()
    assert tbl_nan["Observed_Frequency"].isna().all()


@pytest.mark.parametrize("outcome", [0, 1])
def test_constant_outcomes_error_bar_is_zero(outcome):
    df = _make_pairs(probs=[0.05, 0.08, 0.55, 0.95], obs=[outcome] * 4)
    tbl = compute_reliability_table(df, extract_bins=False)

    populated = tbl["N_Forecasts"] > 0
    assert (tbl.loc[populated, "Observed_Frequency"] == float(outcome)).all()
    assert (tbl.loc[populated, "Error_Bar"] == 0.0).all()


def test_plot_reliability_diagram_matches_compute_reliability_table(tmp_path):
    rng = np.random.default_rng(99)
    probs = rng.uniform(0.0, 1.0, size=200)
    obs = (rng.random(200) < probs).astype(int)
    df = _make_pairs(probs, obs)

    expected = compute_reliability_table(df, day_bins=((1, 5),), extract_bins=True)
    fig, _, plotted_df = plot_reliability_diagram(
        df,
        model="TestModel",
        verification_window=(1, 15),
        day_bins=((1, 5),),
        save_fig=False,
        dir_fig=str(tmp_path),
        extract_bins=True,
        show_plot=False,
    )
    plt.close(fig)

    pdt.assert_frame_equal(plotted_df, expected)

    csv_path = save_reliability_results(
        expected,
        model="TestModel",
        verification_window=(1, 15),
        dir_out=str(tmp_path),
    )
    reloaded = pd.read_csv(csv_path)
    pdt.assert_frame_equal(reloaded, expected)


def test_save_score_results_includes_climatology_trailing_columns_and_metadata(tmp_path):
    score_results = {
        "BS": {"fair_brier_score": 0.12, "bin_fair_brier_scores": {"Days 1-5": 0.12}},
        "BS_ref": {"fair_brier_score": 0.20, "bin_fair_brier_scores": {"Days 1-5": 0.20}},
        "RPS": {"fair_rps": 0.18},
        "RPS_ref": {"fair_rps": 0.25},
        "AUC": {"auc": 0.78, "bin_auc_scores": {"Days 1-5": 0.78}},
        "AUC_ref": {"auc": 0.61, "bin_auc_scores": {"Days 1-5": 0.61}},
        "skill_results": {
            "fair_brier_skill_score": 0.4,
            "fair_rps_skill_score": 0.28,
            "bin_fair_brier_skill_scores": {"Days 1-5": 0.4},
        },
    }
    save_score_results(score_results, model="Demo", verification_window=(1, 15), dir_out=str(tmp_path))

    overall = pd.read_csv(tmp_path / "overall_skill_scores_Demo_1-15.csv")
    assert list(overall.columns) == [
        "Fair_Brier_Score",
        "Fair_Brier_Skill_Score",
        "Fair_RPS",
        "Fair_RPS_Skill_Score",
        "AUC",
        "AUC_ref",
        "Fair_Brier_Score_Climatology",
        "Fair_RPS_Climatology",
    ]
    assert overall.loc[0, "Fair_Brier_Score_Climatology"] == pytest.approx(0.20)
    assert overall.loc[0, "Fair_RPS_Climatology"] == pytest.approx(0.25)

    # Without BS_ref / RPS_ref, trailing columns are NaN
    no_ref = {**score_results, "BS_ref": None, "RPS_ref": None}
    save_score_results(no_ref, model="NoRef", verification_window=(1, 15), dir_out=str(tmp_path))
    overall_no_ref = pd.read_csv(tmp_path / "overall_skill_scores_NoRef_1-15.csv")
    assert np.isnan(overall_no_ref.loc[0, "Fair_Brier_Score_Climatology"])
    assert np.isnan(overall_no_ref.loc[0, "Fair_RPS_Climatology"])

    # Run metadata JSON for probabilistic & deterministic runs
    prob_path = save_run_metadata(
        {
            "model": "EnsModel",
            "probabilistic": True,
            "onset_rule": "moron_robertson",
            "onset_rule_params": {"threshold": 15.0, "follow_days": 0},
            "onset_percentage_threshold": 0.6,
        },
        dir_out=str(tmp_path),
    )
    meta = json.loads(open(prob_path).read())
    expected_rule = resolve_rule("moron_robertson", {"threshold": 15.0, "follow_days": 0})
    assert meta["model"] == "EnsModel"
    assert meta["probabilistic"] is True
    assert meta["onset_rule"] == "moron_robertson"
    assert meta["onset_rule_params"] == expected_rule.params()
    assert meta["onset_rule_fingerprint"] == expected_rule.fingerprint()
    assert meta["momp_version"]
    assert meta["onset_percentage_threshold"] == pytest.approx(0.6)

    det_path = save_run_metadata(
        {"model": "DetModel", "probabilistic": False, "onset_percentage_threshold": 0.5},
        dir_out=str(tmp_path),
    )
    det_meta = json.loads(open(det_path).read())
    assert det_meta["probabilistic"] is False
    assert det_meta["onset_percentage_threshold"] is None
