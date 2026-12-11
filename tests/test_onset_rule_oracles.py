"""Independent pure-Python loop oracles for all 3 OnsetRules, chunking bit-for-bit identity, and end-to-end runs."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import momp.app.bin_skill_score as bin_skill_score
import momp.app.spatial_far_mr_mae as det_spatial
import momp.io.input as momp_input
from momp.lib.convention import Setting
from momp.stats.detect import _forecast_onset_days
from momp.stats.onset_rule import (
    LegacyRule,
    MoronRobertson,
    OnsetRule,
    TwoStageAccumulation,
)


# --------------------------------------------------------------------------- #
# Independent pure-Python naive loop oracles
# --------------------------------------------------------------------------- #
def _oracle_legacy_1d(series, thresh, *, wet_init, wet_spell, dry_spell, dry_extent):
    T = len(series)
    out = np.zeros(T, dtype=bool)
    dry_active = dry_extent > wet_spell
    for d in range(T):
        if d + wet_spell > T:
            continue
        w = series[d : d + wet_spell]
        if any(np.isnan(x) for x in w):
            continue
        if not all(x >= wet_init for x in w):
            continue
        if not (sum(w) > thresh):
            continue
        if dry_active:
            if d + dry_extent > T:
                continue
            ext = series[d : d + dry_extent]
            if any(np.isnan(x) for x in ext):
                continue
            veto = False
            for s in range(dry_extent - dry_spell + 1):
                if all(ext[s + k] < wet_init for k in range(dry_spell)):
                    veto = True
                    break
            if veto:
                continue
        out[d] = True
    return out


def _oracle_two_stage_1d(series, *, stage1_days, stage1_mm, stage2_days, stage2_mm, inclusive):
    T = len(series)
    out = np.zeros(T, dtype=bool)
    for d in range(T):
        if d + stage1_days + stage2_days > T:
            continue
        s1 = series[d : d + stage1_days]
        s2 = series[d + stage1_days : d + stage1_days + stage2_days]
        if any(np.isnan(x) for x in s1) or any(np.isnan(x) for x in s2):
            continue
        t1, t2 = sum(s1), sum(s2)
        if inclusive:
            ok = (t1 >= stage1_mm) and (t2 >= stage2_mm)
        else:
            ok = (t1 > stage1_mm) and (t2 > stage2_mm)
        out[d] = ok
    return out


def _oracle_moron_robertson_1d(series, thresh, *, wet_day_mm, wet_days, threshold, follow_days, dry_window, dry_min_mm):
    T = len(series)
    out = np.zeros(T, dtype=bool)
    eff_thresh = threshold if threshold is not None else thresh
    veto_active = follow_days > 0
    for d in range(T):
        if np.isnan(series[d]) or not (series[d] > wet_day_mm):
            continue
        if d + wet_days > T:
            continue
        w = series[d : d + wet_days]
        if any(np.isnan(x) for x in w) or not (sum(w) > eff_thresh):
            continue
        if veto_active:
            if d + follow_days > T:
                continue
            f = series[d : d + follow_days]
            if any(np.isnan(x) for x in f):
                continue
            veto = False
            for s in range(follow_days - dry_window + 1):
                if sum(f[s : s + dry_window]) < dry_min_mm:
                    veto = True
                    break
            if veto:
                continue
        out[d] = True
    return out


def _apply_oracle_nd(rain_da, thresh, oracle_fn):
    arr = rain_da.values
    shape = arr.shape
    out = np.zeros(shape, dtype=bool)
    is_scalar = np.isscalar(thresh) or thresh is None
    for idx in np.ndindex(shape[:-1]):
        if is_scalar:
            th = thresh
        else:
            # Map (lat, lon) coords from idx
            lat_ax = rain_da.get_axis_num("lat")
            lon_ax = rain_da.get_axis_num("lon")
            th = float(thresh.isel(lat=idx[lat_ax], lon=idx[lon_ax]).item())
        out[idx] = oracle_fn(arr[idx], th)
    return out


def _build_tricky_rain(seed, shape=(3, 4, 2, 2, 45)):
    """Randomized multi-dim rainfall with injected zeros, NaNs, and exact boundary values."""
    rng = np.random.default_rng(seed)
    rain = rng.exponential(scale=5.0, size=shape)
    rain[rng.random(shape) < 0.35] = 0.0
    rain[rng.random(shape) < 0.08] = 1.0  # exact wet_init / wet_day_mm boundary
    rain[rng.random(shape) < 0.06] = 5.0  # exact dry_min_mm / stage sums boundary
    rain[rng.random(shape) < 0.04] = np.nan
    return xr.DataArray(
        rain,
        dims=("init_time", "member", "lat", "lon", "step"),
        coords={
            "init_time": pd.date_range("2021-05-01", periods=shape[0], freq="4D"),
            "member": np.arange(shape[1]),
            "lat": np.arange(shape[2], dtype=float),
            "lon": np.arange(shape[3], dtype=float),
            "step": np.arange(1, shape[4] + 1),
        },
    )


# --------------------------------------------------------------------------- #
# Oracle equivalence tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "params",
    [
        dict(wet_init=1.0, wet_spell=3, dry_spell=0, dry_extent=0),
        dict(wet_init=1.0, wet_spell=3, dry_spell=4, dry_extent=12),
        dict(wet_init=2.0, wet_spell=4, dry_spell=5, dry_extent=15),
    ],
)
def test_legacy_rule_matches_naive_oracle(params):
    rain = _build_tricky_rain(seed=11)
    thresh = xr.DataArray(
        np.array([[10.0, 15.0], [5.0, 20.0]]),
        dims=("lat", "lon"),
        coords={"lat": rain.lat, "lon": rain.lon},
    )
    # Inject exact equality case: sum([5, 5, 5]) == 15.0 == thresh[0, 1] (must be False since >)
    rain.values[0, 0, 0, 1, 2:5] = [5.0, 5.0, 5.0]
    rain.values[0, 0, 0, 1, 5:18] = 5.0

    rule = LegacyRule(**params)
    got = rule(rain, thresh, dim="step").values
    expected = _apply_oracle_nd(rain, thresh, lambda s, th: _oracle_legacy_1d(s, th, **params))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("inclusive", [True, False])
def test_two_stage_rule_matches_naive_oracle(inclusive):
    rain = _build_tricky_rain(seed=22)
    params = dict(stage1_days=5, stage1_mm=10.0, stage2_days=8, stage2_mm=20.0, inclusive=inclusive)
    # Exact boundary: stage1 sums to 10.0, stage2 sums to 20.0
    rain.values[0, 0, 0, 0, 0:5] = 2.0
    rain.values[0, 0, 0, 0, 5:13] = 2.5

    rule = TwoStageAccumulation(**params)
    got = rule(rain, thresh=None, dim="step").values
    expected = _apply_oracle_nd(rain, None, lambda s, _: _oracle_two_stage_1d(s, **params))
    np.testing.assert_array_equal(got, expected)
    assert bool(got[0, 0, 0, 0, 0]) is inclusive


@pytest.mark.parametrize("follow_days", [0, 14])
@pytest.mark.parametrize("use_scalar_threshold", [True, False])
def test_moron_robertson_rule_matches_naive_oracle(follow_days, use_scalar_threshold):
    rain = _build_tricky_rain(seed=33)
    thresh_2d = xr.DataArray(
        np.array([[12.0, 18.0], [8.0, 22.0]]),
        dims=("lat", "lon"),
        coords={"lat": rain.lat, "lon": rain.lon},
    )
    params = dict(
        wet_day_mm=1.0,
        wet_days=4,
        threshold=15.0 if use_scalar_threshold else None,
        follow_days=follow_days,
        dry_window=5,
        dry_min_mm=5.0,
    )
    # Exact boundary: first day == 1.0 (must fail since >), then day 1 > 1.0 & dry_window sum == 5.0 (passes >=)
    rain.values[0, 0, 0, 0, 0] = 1.0
    rain.values[0, 0, 0, 0, 1:5] = 6.0
    rain.values[0, 0, 0, 0, 5:16] = 1.0  # 5-day sub-sum == 5.0 >= dry_min_mm

    rule = MoronRobertson(**params)
    got = rule(rain, thresh_2d, dim="step").values
    expected = _apply_oracle_nd(rain, thresh_2d, lambda s, th: _oracle_moron_robertson_1d(s, th, **params))
    np.testing.assert_array_equal(got, expected)
    assert not got[0, 0, 0, 0, 0]


# --------------------------------------------------------------------------- #
# Chunked vs unchunked _forecast_onset_days bit-for-bit equality
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "rule",
    [
        LegacyRule(wet_init=1.0, wet_spell=3, dry_spell=5, dry_extent=12),
        TwoStageAccumulation(stage1_days=4, stage1_mm=8.0, stage2_days=6, stage2_mm=15.0),
        MoronRobertson(wet_day_mm=1.0, wet_days=4, threshold=12.0, follow_days=12, dry_window=4, dry_min_mm=4.0),
    ],
    ids=["legacy", "two_stage", "moron_robertson"],
)
@pytest.mark.parametrize("mok", [None, (5, 25)])
def test_forecast_onset_days_chunked_equals_unchunked_bit_for_bit(rule, mok):
    rain = _build_tricky_rain(seed=77, shape=(19, 5, 3, 2, 40))
    thresh = xr.DataArray(
        np.full((3, 2), 12.0),
        dims=("lat", "lon"),
        coords={"lat": rain.lat, "lon": rain.lon},
    )

    unchunked = _forecast_onset_days(rain, thresh, rule, max_forecast_day=20, mok=mok, chunk_size=None)
    chunked_8 = _forecast_onset_days(rain, thresh, rule, max_forecast_day=20, mok=mok, chunk_size=8)
    chunked_3 = _forecast_onset_days(rain, thresh, rule, max_forecast_day=20, mok=mok, chunk_size=3)

    xr.testing.assert_identical(chunked_8, unchunked)
    xr.testing.assert_identical(chunked_3, unchunked)


# --------------------------------------------------------------------------- #
# uses_threshold schema contract
# --------------------------------------------------------------------------- #
def test_uses_threshold_schema_contract():
    assert OnsetRule.uses_threshold == "optional"
    assert LegacyRule.uses_threshold == "required"
    assert LegacyRule.schema()["uses_threshold"] == "required"
    assert MoronRobertson.uses_threshold == "optional"
    assert MoronRobertson.schema()["uses_threshold"] == "optional"
    assert TwoStageAccumulation.uses_threshold == "ignored"
    assert TwoStageAccumulation.schema()["uses_threshold"] == "ignored"
    assert LegacyRule().describe()["uses_threshold"] == "required"


# --------------------------------------------------------------------------- #
# End-to-end deterministic & probabilistic scoring for all 3 onset rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "rule_name,rule_params",
    [
        ("legacy", {"wet_init": 1.0, "wet_spell": 3, "dry_spell": 0, "dry_extent": 0}),
        ("two_stage", {"stage1_days": 3, "stage1_mm": 12.0, "stage2_days": 5, "stage2_mm": 20.0}),
        ("moron_robertson", {"wet_day_mm": 1.0, "wet_days": 3, "threshold": 15.0, "follow_days": 0}),
    ],
)
def test_end_to_end_det_and_prob_for_all_three_rules(tmp_path, rule_name, rule_params):
    obs_dir = tmp_path / "obs"
    det_dir = tmp_path / "det"
    ens_dir = tmp_path / "ens"
    obs_dir.mkdir()
    det_dir.mkdir()
    ens_dir.mkdir()

    years = (2021, 2022)
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])

    onset_dates_by_year = {2021: "2021-05-20", 2022: "2022-06-02"}
    for year in years:
        times = pd.date_range(f"{year}-04-15", f"{year}-09-15", freq="D")
        obs_rain = np.zeros((len(times), 2, 2), dtype=float)
        # Sustained monsoon rain starting on distinct dates per year so all 3 rules find onset with clim spread
        target_dt = pd.Timestamp(onset_dates_by_year[year])
        start_idx = times.get_loc(target_dt)
        obs_rain[start_idx : start_idx + 20, :, :] = 8.0
        xr.Dataset(
            {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
            coords={"time": times, "lat": lats, "lon": lons},
        ).to_netcdf(obs_dir / f"{year}.nc")

        init_dates = momp_input.get_initialization_dates(
            year,
            date_filter_year=2024,
            init_days=(0, 3),
            start_date=(year, 5, 1),
            end_date=(year, 6, 15),
        )
        steps = np.arange(1, 35)
        det_rain = np.zeros((len(init_dates), len(steps), 2, 2), dtype=float)
        ens_rain = np.zeros((len(init_dates), 4, len(steps), 2, 2), dtype=float)
        for t_idx, init_dt in enumerate(init_dates):
            lead = (target_dt - init_dt).days
            if 1 <= lead <= 18:
                det_rain[t_idx, lead - 1 : lead + 12, :, :] = 8.0
                for m in range(4):
                    m_lead = max(1, lead + (m - 1))
                    ens_rain[t_idx, m, m_lead - 1 : min(len(steps), m_lead + 12), :, :] = 8.0

        xr.Dataset(
            {"tp": (("init_time", "step", "lat", "lon"), det_rain)},
            coords={"init_time": init_dates, "step": steps, "lat": lats, "lon": lons},
        ).to_netcdf(det_dir / f"{year}.nc")

        xr.Dataset(
            {"tp": (("init_time", "member", "step", "lat", "lon"), ens_rain)},
            coords={
                "init_time": init_dates,
                "member": np.arange(4),
                "step": steps,
                "lat": lats,
                "lon": lons,
            },
        ).to_netcdf(ens_dir / f"{year}.nc")

    # 1. Deterministic spatial scoring
    out_det = tmp_path / f"out_det_{rule_name}"
    cfg_det = SimpleNamespace(
        probabilistic=False,
        layout=("model", "verification_window"),
        model_list=("DetModel",),
        verification_window_list=((1, 15),),
        tolerance_days_list=(3,),
        day_bins=((1, 5), (6, 10), (11, 15)),
        model_dir_list=(str(det_dir),),
        model_var_list=("tp",),
        file_pattern_list=("{}.nc",),
        unit_cvt_list=(None,),
        members="All",
        years=years,
        years_clim=years,
        obs="SYNTH",
        obs_var="RAINFALL",
        thresh_file=None,
        thresh_var=None,
        wet_threshold=15.0,
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        onset_rule=rule_name,
        onset_rule_params=rule_params,
        fallback_date=None,
        mok=None,
        onset_percentage_threshold=0.5,
        max_forecast_day=15,
        ref_model="climatology",
        ref_model_var="RAINFALL",
        case_name=None,
        region="custom_test",
    )
    setting_det = Setting(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        ref_model_dir=str(obs_dir),
        ref_model_file_pattern="{}.nc",
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(2021, 5, 1),
        end_date=(2022, 6, 15),
        start_year_clim=2021,
        end_year_clim=2022,
        lat_min=9.0,
        lat_max=12.0,
        lon_min=39.0,
        lon_max=42.0,
        land_only=False,
        shp_only=False,
        dir_out=str(out_det),
        dir_fig=str(out_det / "fig"),
        save_nc_spatial_far_mr_mae=True,
        save_nc_climatology=True,
        parallel=False,
    )
    det_spatial.spatial_far_mr_mae_map(cfg=cfg_det, setting=setting_det)

    det_meta = json.loads((out_det / "run_metadata_DetModel.json").read_text())
    assert det_meta["onset_rule"] == rule_name
    assert det_meta["probabilistic"] is False
    assert (out_det / "spatial_metrics_DetModel_1-15.nc").exists()

    # 2. Probabilistic skill + reliability + single-pass spatial metrics
    out_prob = tmp_path / f"out_prob_{rule_name}"
    cfg_prob = SimpleNamespace(**vars(cfg_det))
    cfg_prob.probabilistic = True
    cfg_prob.model_list = ("EnsModel",)
    cfg_prob.model_dir_list = (str(ens_dir),)

    setting_prob = Setting(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        ref_model_dir=str(obs_dir),
        ref_model_file_pattern="{}.nc",
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(2021, 5, 1),
        end_date=(2022, 6, 15),
        start_year_clim=2021,
        end_year_clim=2022,
        lat_min=9.0,
        lat_max=12.0,
        lon_min=39.0,
        lon_max=42.0,
        land_only=False,
        shp_only=False,
        BS=True,
        RPS=True,
        AUC=True,
        Reliability=True,
        skill_score=True,
        dir_out=str(out_prob),
        dir_fig=str(out_prob / "fig"),
        save_csv_score=True,
        save_nc_spatial_far_mr_mae=True,
        save_nc_climatology=True,
        parallel=False,
    )
    bin_skill_score.skill_score_in_bins(cfg=cfg_prob, setting=setting_prob)

    prob_meta = json.loads((out_prob / "run_metadata_EnsModel.json").read_text())
    assert prob_meta["onset_rule"] == rule_name
    assert prob_meta["probabilistic"] is True
    assert (out_prob / "overall_skill_scores_EnsModel_1-15.csv").exists()
    assert (out_prob / "reliability_EnsModel_1-15.csv").exists()
    assert (out_prob / "spatial_metrics_EnsModel_1-15.nc").exists()
