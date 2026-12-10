"""Tests for single-pass ensemble spatial metrics, climatology DOY derivation, and regression fixes."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import momp.app.bin_skill_score as bin_skill_score
import momp.app.ens_spatial_far_mr_mae as ens_spatial
import momp.io.input as momp_input
from momp.io.output import save_metrics_to_netcdf
from momp.lib.convention import Setting
from momp.stats.climatology import (
    climatological_onset_doy_from_dataset,
    compute_climatological_onset,
    compute_climatological_onset_dataset,
    compute_climatology_as_forecast,
)
from momp.stats.detect import compute_onset_for_all_members


def _write_synthetic_archive(base_dir, years=(2020, 2021, 2022), n_members=4):
    """Write compact multi-year obs and ensemble forecast NetCDFs for end-to-end tests."""
    obs_dir = base_dir / "obs"
    model_dir = base_dir / "model"
    obs_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])
    rng = np.random.default_rng(2024)

    for year in years:
        times = pd.date_range(f"{year}-04-01", f"{year}-09-30", freq="D")
        obs_rain = np.zeros((len(times), len(lats), len(lons)), dtype=float)
        # Put clear wet spells on different dates per cell & year; leave cell (1,1) dry in 2021
        for i in range(len(lats)):
            for j in range(len(lons)):
                if year == 2021 and i == 1 and j == 1:
                    continue
                onset_offset = 45 + 5 * i + 4 * j + (year - years[0]) * 3
                obs_rain[onset_offset : onset_offset + 5, i, j] = 10.0
        obs_ds = xr.Dataset(
            {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
            coords={"time": times, "lat": lats, "lon": lons},
        )
        obs_ds.to_netcdf(obs_dir / f"{year}.nc")

        init_dates = momp_input.get_initialization_dates(
            year,
            date_filter_year=2024,
            init_days=(0, 3),
            start_date=(year, 5, 1),
            end_date=(year, 6, 30),
        )
        steps = np.arange(1, 35)
        fcst_rain = np.zeros((len(init_dates), n_members, len(steps), len(lats), len(lons)), dtype=float)
        for t_idx, init_dt in enumerate(init_dates):
            for i in range(len(lats)):
                for j in range(len(lons)):
                    target_dt = pd.Timestamp(f"{year}-04-01") + pd.Timedelta(
                        days=45 + 5 * i + 4 * j + (year - years[0]) * 3
                    )
                    for m in range(n_members):
                        lead = (target_dt - init_dt).days + int(rng.integers(-3, 5))
                        if 1 <= lead <= 30:
                            fcst_rain[t_idx, m, lead - 1 : lead + 3, i, j] = 10.0

        fcst_ds = xr.Dataset(
            {"tp": (("init_time", "member", "step", "lat", "lon"), fcst_rain)},
            coords={
                "init_time": init_dates,
                "member": np.arange(n_members),
                "step": steps,
                "lat": lats,
                "lon": lons,
            },
        )
        fcst_ds.to_netcdf(model_dir / f"{year}.nc")

    return obs_dir, model_dir


def _build_cfg_and_setting(obs_dir, model_dir, out_dir, *, years=(2020, 2021, 2022), save_csv_score=True):
    cfg = SimpleNamespace(
        probabilistic=True,
        layout=("model", "verification_window"),
        model_list=("DemoEns",),
        verification_window_list=((1, 15), (16, 30)),
        tolerance_days_list=(3, 5),
        day_bins=((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)),
        model_dir_list=(str(model_dir),),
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
        wet_threshold=20.0,
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        onset_rule="legacy",
        onset_rule_params=None,
        fallback_date=None,
        mok=None,
        onset_percentage_threshold=0.5,
        max_forecast_day=30,
        ref_model="climatology",
        ref_model_var="RAINFALL",
        case_name=None,
        region="custom_test",
    )
    setting = Setting(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        ref_model_dir=str(obs_dir),
        ref_model_file_pattern="{}.nc",
        ref_model_unit_cvt=None,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(years[0], 5, 1),
        end_date=(years[-1], 6, 30),
        start_year_clim=years[0],
        end_year_clim=years[-1],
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
        dir_out=str(out_dir),
        dir_fig=str(out_dir / "fig"),
        save_csv_score=save_csv_score,
        save_nc_spatial_far_mr_mae=True,
        save_nc_climatology=True,
        save_fig=False,
        plot_spatial_far_mr_mae=False,
        plot_heatmap_bss_auc=False,
        plot_reliability=False,
        plot_climatology_onset=False,
        plot_panel_heatmap_error=False,
        plot_panel_heatmap_skill=False,
        plot_bar_bss_rpss_auc=False,
        parallel=False,
    )
    return cfg, setting


def test_single_pass_ens_spatial_metrics_matches_standalone_bit_for_bit(tmp_path, monkeypatch):
    obs_dir, model_dir = _write_synthetic_archive(tmp_path)
    out_single = tmp_path / "out_single"
    out_standalone = tmp_path / "out_standalone"

    # Count disk loads during single-pass bin_skill_score
    load_counts = {"obs": 0, "fcst": 0}
    orig_load_obs = momp_input.load_imd_rainfall
    orig_load_fcst = momp_input.get_forecast_probabilistic_twice_weekly

    def tracked_obs(*args, **kwargs):
        load_counts["obs"] += 1
        return orig_load_obs(*args, **kwargs)

    def tracked_fcst(*args, **kwargs):
        load_counts["fcst"] += 1
        return orig_load_fcst(*args, **kwargs)

    import momp.stats.bins as bins_mod
    import momp.stats.climatology as clim_mod

    monkeypatch.setattr(bins_mod, "load_imd_rainfall", tracked_obs)
    monkeypatch.setattr(clim_mod, "load_imd_rainfall", tracked_obs)
    monkeypatch.setattr(bins_mod, "get_forecast_probabilistic_twice_weekly", tracked_fcst)

    cfg_single, setting_single = _build_cfg_and_setting(obs_dir, model_dir, out_single)
    bin_skill_score.skill_score_in_bins(cfg=cfg_single, setting=setting_single)

    # 3 years forecast + 3 years clim obs; no extra reloads for 2 verification windows or spatial NetCDFs!
    assert load_counts["fcst"] == 3
    assert load_counts["obs"] == 6

    # Standalone ens_spatial_far_mr_mae_map into separate directory
    cfg_standalone, setting_standalone = _build_cfg_and_setting(obs_dir, model_dir, out_standalone)
    ens_spatial.ens_spatial_far_mr_mae_map(cfg=cfg_standalone, setting=setting_standalone)

    for fname in (
        "spatial_metrics_DemoEns_1-15.nc",
        "spatial_metrics_DemoEns_16-30.nc",
        "spatial_metrics_climatology_1-15.nc",
        "spatial_metrics_climatology_16-30.nc",
        "climatology_onset_doy_2020-2022.nc",
    ):
        ds_single = xr.open_dataset(out_single / fname)
        ds_standalone = xr.open_dataset(out_standalone / fname)
        try:
            assert set(ds_single.data_vars) == set(ds_standalone.data_vars), fname
            for var in ds_standalone.data_vars:
                np.testing.assert_array_equal(ds_single[var].values, ds_standalone[var].values)
            if fname.startswith("spatial_metrics_"):
                assert ds_single.attrs["onset_percentage_threshold"] == pytest.approx(0.5)
                assert ds_single.attrs["onset_percentage_threshold"] == ds_standalone.attrs["onset_percentage_threshold"]
        finally:
            ds_single.close()
            ds_standalone.close()

    # Reliability CSVs, overall CSVs with climatology columns, and run metadata JSON exist
    for win in ("1-15", "16-30"):
        rel_df = pd.read_csv(out_single / f"reliability_DemoEns_{win}.csv")
        assert len(rel_df) == 10
        assert rel_df["N_Forecasts"].sum() > 0
        overall_df = pd.read_csv(out_single / f"overall_skill_scores_DemoEns_{win}.csv")
        assert "Fair_Brier_Score_Climatology" in overall_df.columns
        assert "Fair_RPS_Climatology" in overall_df.columns
        assert np.isfinite(overall_df.loc[0, "Fair_Brier_Score_Climatology"])
        assert np.isfinite(overall_df.loc[0, "Fair_RPS_Climatology"])

    meta = json.loads((out_single / "run_metadata_DemoEns.json").read_text())
    assert meta["model"] == "DemoEns"
    assert meta["probabilistic"] is True
    assert meta["onset_rule"] == "legacy"
    assert meta["onset_percentage_threshold"] == pytest.approx(0.5)


def test_deterministic_netcdf_omits_onset_percentage_threshold(tmp_path):
    cfg_det = {
        "dir_out": str(tmp_path),
        "case_name": "det_case",
        "model": "Det",
        "probabilistic": False,
        "onset_percentage_threshold": 0.5,
    }
    save_metrics_to_netcdf({"mae": (("lat",), np.zeros(2))}, cfg_det)
    with xr.open_dataset(tmp_path / "spatial_metrics_det_case.nc") as ds:
        assert "onset_percentage_threshold" not in ds.attrs

    cfg_prob = {**cfg_det, "case_name": "prob_case", "probabilistic": True}
    save_metrics_to_netcdf({"mae": (("lat",), np.zeros(2))}, cfg_prob)
    with xr.open_dataset(tmp_path / "spatial_metrics_prob_case.nc") as ds:
        assert ds.attrs["onset_percentage_threshold"] == pytest.approx(0.5)


def test_climatological_onset_doy_from_dataset_matches_compute_climatological_onset(tmp_path):
    """Bit-for-bit match including leap year (2020, 2024), partial NaTs, and all-NaT cells."""
    obs_dir = tmp_path / "obs"
    obs_dir.mkdir()
    years = (2020, 2021, 2024)
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])

    for year in years:
        times = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        rain = np.zeros((len(times), 2, 2), dtype=float)
        # (0, 0): valid in all years (hits leap day DOY shift in 2020 & 2024!)
        start_00 = pd.Timestamp(f"{year}-06-05")
        idx_00 = times.get_loc(start_00)
        rain[idx_00 : idx_00 + 3, 0, 0] = 10.0
        # (0, 1): valid only in 2020 & 2024 (NaT in 2021)
        if year != 2021:
            idx_01 = times.get_loc(pd.Timestamp(f"{year}-06-12"))
            rain[idx_01 : idx_01 + 3, 0, 1] = 10.0
        # (1, 0): valid only in 2021
        if year == 2021:
            idx_10 = times.get_loc(pd.Timestamp(f"{year}-05-20"))
            rain[idx_10 : idx_10 + 3, 1, 0] = 10.0
        # (1, 1): always dry -> NaT in all years
        xr.Dataset(
            {"RAINFALL": (("time", "lat", "lon"), rain)},
            coords={"time": times, "lat": lats, "lon": lons},
        ).to_netcdf(obs_dir / f"{year}.nc")

    common = dict(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        obs_var="RAINFALL",
        obs_unit_cvt=None,
        region="custom_test",
        nc_mask=None,
        shpfile_dir=None,
        polygon=False,
        lat_min=9.0,
        lat_max=12.0,
        lon_min=39.0,
        lon_max=42.0,
        land_only=False,
        shp_only=False,
        thresh_file=None,
        thresh_var=None,
        wet_threshold=20.0,
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        start_date=(2020, 5, 1),
        end_date=(2024, 8, 31),
        fallback_date=None,
        mok=None,
        years_clim=years,
    )

    direct = compute_climatological_onset(**common)
    dataset_3d = compute_climatological_onset_dataset(**common)
    derived = climatological_onset_doy_from_dataset(dataset_3d)

    np.testing.assert_array_equal(derived.values, direct.values)
    assert np.isnan(derived.sel(lat=11.0, lon=41.0).item())
    assert np.isfinite(derived.sel(lat=10.0, lon=40.0).item())
    assert np.isfinite(derived.sel(lat=10.0, lon=41.0).item())


def test_onset_percentage_threshold_boundary():
    """Exactly 2 of 4 members with onset satisfies threshold=0.5 but not threshold=0.75."""
    steps = np.arange(1, 13)
    rain = np.zeros((1, 4, len(steps), 1, 1), dtype=float)
    # Members 0 and 1 find onset on day 2 and day 4 (mean = 3); members 2 and 3 have no onset
    rain[0, 0, 1:4, 0, 0] = 10.0
    rain[0, 1, 3:6, 0, 0] = 10.0
    p_model = xr.DataArray(
        rain,
        dims=("init_time", "member", "step", "lat", "lon"),
        coords={
            "init_time": [pd.Timestamp("2022-06-01")],
            "member": [0, 1, 2, 3],
            "step": steps,
            "lat": [10.0],
            "lon": [40.0],
        },
    )
    onset_da = xr.DataArray(
        np.array([["2022-06-20"]], dtype="datetime64[ns]"),
        dims=("lat", "lon"),
        coords={"lat": [10.0], "lon": [40.0]},
    )

    base = dict(
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        members=None,
        max_forecast_day=10,
        mok=None,
        end_date=(2022, 8, 31),
    )

    _, mean_half = compute_onset_for_all_members(
        p_model, 20.0, onset_da, onset_percentage_threshold=0.5, **base
    )
    assert mean_half["onset_day"].iloc[0] == 3
    assert mean_half["onset_date"].iloc[0] == "2022-06-04"
    assert mean_half["member_onset_count"].iloc[0] == 2
    assert mean_half["onset_percentage"].iloc[0] == pytest.approx(0.5)

    _, mean_three_quarters = compute_onset_for_all_members(
        p_model, 20.0, onset_da, onset_percentage_threshold=0.75, **base
    )
    assert pd.isna(mean_three_quarters["onset_day"].iloc[0])
    assert mean_three_quarters["onset_date"].iloc[0] is None


def test_compute_climatology_as_forecast_with_nan_cells_no_unbound_or_stale_date():
    """Regression test: NaN clim DOY as first cell (UnboundLocalError) and after valid cell (stale date)."""
    lats = [10.0, 11.0]
    lons = [40.0, 41.0]
    # First cell (0,0) is NaN; (0,1) is valid (DOY 160); (1,0) is NaN (must NOT inherit (0,1)'s date!)
    clim_doy = xr.DataArray(
        np.array([[np.nan, 160.0], [np.nan, 165.0]]),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )
    obs_da = xr.DataArray(
        np.full((2, 2), np.datetime64("2022-06-20"), dtype="datetime64[ns]"),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )
    init_dates = pd.DatetimeIndex(["2022-06-01"])

    df = compute_climatology_as_forecast(
        clim_doy, 2022, init_dates, obs_da, max_forecast_day=30, mok=None
    )

    assert len(df) == 4
    nan_rows = df[df["climatological_onset_doy"].isna()]
    assert len(nan_rows) == 2
    assert nan_rows["climatological_onset_date"].isna().all()
    assert nan_rows["onset_date"].isna().all()
    assert nan_rows["onset_day"].isna().all()

    valid_rows = df[df["climatological_onset_doy"].notna()]
    assert len(valid_rows) == 2
    assert valid_rows["climatological_onset_date"].notna().all()


def test_skill_score_in_bins_save_csv_score_false_no_unbound_local_error(tmp_path):
    obs_dir, model_dir = _write_synthetic_archive(tmp_path, years=(2020, 2021), n_members=3)
    out_dir = tmp_path / "out_no_csv"
    cfg, setting = _build_cfg_and_setting(
        obs_dir, model_dir, out_dir, years=(2020, 2021), save_csv_score=False
    )
    setting.save_nc_spatial_far_mr_mae = False

    # Previously raised UnboundLocalError on binned_data / overall_scores
    bin_skill_score.skill_score_in_bins(cfg=cfg, setting=setting)
    assert not list(out_dir.glob("*.csv"))
