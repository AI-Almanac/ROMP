"""Tests for non-climatology ref_model probabilistic skill scoring, caching, and ROMPValidator."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import momp.app.bin_skill_score as bin_skill_score
import momp.io.input as momp_input
import momp.metrics.skill as skill
from momp.lib.assertion import ROMPConfigError, ROMPValidator
from momp.lib.convention import Setting


def _write_two_model_archive(tmp_path):
    """Write obs + two distinct ensemble models: ModelA (accurate) and ModelB (noisy/biased)."""
    obs_dir = tmp_path / "obs"
    model_a_dir = tmp_path / "model_a"
    model_b_dir = tmp_path / "model_b"
    for d in (obs_dir, model_a_dir, model_b_dir):
        d.mkdir()

    years = (2021, 2022)
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])
    steps = np.arange(1, 35)

    for year in years:
        times = pd.date_range(f"{year}-04-15", f"{year}-09-15", freq="D")
        obs_rain = np.zeros((len(times), 2, 2), dtype=float)
        onset_dt = pd.Timestamp(f"{year}-05-25")
        idx = times.get_loc(onset_dt)
        obs_rain[idx : idx + 5, :, :] = 10.0
        xr.Dataset(
            {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
            coords={"time": times, "lat": lats, "lon": lons},
        ).to_netcdf(obs_dir / f"{year}.nc")

        init_dates = momp_input.get_initialization_dates(
            year,
            date_filter_year=2024,
            init_days=(0, 3),
            start_date=(year, 5, 1),
            end_date=(year, 6, 10),
        )
        rain_a = np.zeros((len(init_dates), 4, len(steps), 2, 2), dtype=float)
        rain_b = np.zeros((len(init_dates), 4, len(steps), 2, 2), dtype=float)

        for t_idx, init_dt in enumerate(init_dates):
            true_lead = (onset_dt - init_dt).days
            # ModelA: modest spread around true onset so fair BS / fair RPS are strictly positive
            for m, offset in enumerate((-3, -1, 2, 4)):
                lead = true_lead + offset
                if 1 <= lead <= 30:
                    rain_a[t_idx, m, lead - 1 : lead + 3, :, :] = 10.0
            # ModelB: biased late by +8 to +14 days (worse skill)
            for m, offset in enumerate((8, 10, 12, 14)):
                lead = true_lead + offset
                if 1 <= lead <= 30:
                    rain_b[t_idx, m, lead - 1 : lead + 3, :, :] = 10.0

        for out_dir, arr, var_name in (
            (model_a_dir, rain_a, "tp"),
            (model_b_dir, rain_b, "pr"),
        ):
            xr.Dataset(
                {var_name: (("init_time", "member", "step", "lat", "lon"), arr)},
                coords={
                    "init_time": init_dates,
                    "member": np.arange(4),
                    "step": steps,
                    "lat": lats,
                    "lon": lons,
                },
            ).to_netcdf(out_dir / f"{year}.nc")

    return obs_dir, model_a_dir, model_b_dir, years


def _score_kwargs(obs_dir, model_dir, ref_model, ref_dir, ref_var, years, day_bins):
    return dict(
        BS=True,
        RPS=True,
        AUC=True,
        skill_score=True,
        model="ModelA",
        ref_model=ref_model,
        ref_model_dir=str(ref_dir),
        ref_model_var=ref_var,
        ref_model_file_pattern="{}.nc",
        ref_model_unit_cvt=None,
        years=years,
        years_clim=years,
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        obs_var="RAINFALL",
        obs_unit_cvt=None,
        thresh_file=None,
        thresh_var=None,
        wet_threshold=20.0,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(years[0], 5, 1),
        end_date=(years[-1], 6, 10),
        model_dir=str(model_dir),
        model_var="tp",
        unit_cvt=None,
        file_pattern="{}.nc",
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        fallback_date=None,
        mok=None,
        members=None,
        onset_percentage_threshold=0.5,
        max_forecast_day=30,
        day_bins=day_bins,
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
        parallel=False,
    )


def test_non_climatology_ref_model_self_comparison_yields_zero_skill(tmp_path):
    obs_dir, model_a_dir, _, years = _write_two_model_archive(tmp_path)
    bins = ((1, 5), (6, 10), (11, 15))

    kw = _score_kwargs(obs_dir, model_a_dir, "ModelA", model_a_dir, "tp", years, bins)
    res = skill.create_score_results(**kw)

    assert res["BS"]["fair_brier_score"] == pytest.approx(res["BS_ref"]["fair_brier_score"])
    assert res["RPS"]["fair_rps"] == pytest.approx(res["RPS_ref"]["fair_rps"])
    assert res["AUC"]["auc"] == pytest.approx(res["AUC_ref"]["auc"])
    assert res["skill_results"]["fair_brier_skill_score"] == pytest.approx(0.0, abs=1e-12)
    assert res["skill_results"]["fair_rps_skill_score"] == pytest.approx(0.0, abs=1e-12)
    for bss_val in res["skill_results"]["bin_fair_brier_skill_scores"].values():
        assert bss_val == pytest.approx(0.0, abs=1e-12)


def test_non_climatology_ref_model_distinct_models_and_cache_reuse(tmp_path, monkeypatch):
    obs_dir, model_a_dir, model_b_dir, years = _write_two_model_archive(tmp_path)
    full_bins = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30))
    win1_bins = ((1, 5), (6, 10), (11, 15))
    win2_bins = ((16, 20), (21, 25), (26, 30))

    # Uncached distinct-model scoring must use ModelB's dir/var (not ModelA's!)
    kw_full = _score_kwargs(obs_dir, model_a_dir, "ModelB", model_b_dir, "pr", years, full_bins)
    res_uncached_w1 = skill.create_score_results(**{**kw_full, "day_bins": win1_bins})

    # ModelA is much closer to truth than ModelB, so skill vs ModelB must be strictly positive!
    assert res_uncached_w1["BS"]["fair_brier_score"] < res_uncached_w1["BS_ref"]["fair_brier_score"]
    assert res_uncached_w1["skill_results"]["fair_brier_skill_score"] > 0.0
    assert res_uncached_w1["skill_results"]["fair_rps_skill_score"] > 0.0

    # prepare_score_cache populates _ref_obs_df_all once and avoids recomputing across windows
    cache = skill.prepare_score_cache(**kw_full)
    assert cache["_ref_obs_df_all"] is not None
    assert cache["_clim_onset"] is None

    def fail_pairs(**kwargs):
        raise AssertionError("Should reuse cached forecast & ref pairs without reloading")

    monkeypatch.setattr(skill, "multi_year_forecast_obs_pairs", fail_pairs)

    res_cached_w1 = skill.create_score_results(**{**kw_full, "day_bins": win1_bins}, **cache)
    res_cached_w2 = skill.create_score_results(**{**kw_full, "day_bins": win2_bins}, **cache)

    assert res_cached_w1["skill_results"]["fair_brier_skill_score"] == pytest.approx(
        res_uncached_w1["skill_results"]["fair_brier_skill_score"]
    )
    assert res_cached_w1["skill_results"]["fair_rps_skill_score"] == pytest.approx(
        res_uncached_w1["skill_results"]["fair_rps_skill_score"]
    )
    assert np.isfinite(res_cached_w2["BS_ref"]["fair_brier_score"])


def test_validator_catches_start_year_clim_after_end_year_clim():
    base_cfg = {
        "model_list": ("AIFS",),
        "start_date": (2019, 5, 1),
        "end_date": (2024, 7, 31),
        "start_year_clim": 2025,
        "end_year_clim": 2000,
        "verification_window_list": ((1, 15),),
        "tolerance_days_list": (3,),
        "day_bins": ((1, 5), (6, 10), (11, 15)),
        "max_forecast_day": 30,
        "probabilistic": False,
        "onset_rule": "legacy",
        "onset_rule_params": None,
        "wet_init": 1.0,
        "wet_spell": 3,
        "dry_spell": 0,
        "dry_extent": 0,
        "thresh_file": None,
    }

    with pytest.raises(ROMPConfigError, match="start_year_clim"):
        ROMPValidator(base_cfg).validate()

    # Valid climatology year range passes
    valid_cfg = {**base_cfg, "start_year_clim": 1998, "end_year_clim": 2024}
    assert ROMPValidator(valid_cfg).validate() is True


def test_ref_model_isolates_model_dims_and_members(tmp_path):
    """Non-climatology ref_model uses ref_model_dims (not primary model_dims) and all its own members."""
    obs_dir = tmp_path / "obs"
    model_a_dir = tmp_path / "model_a"
    model_b_dir = tmp_path / "model_b"
    for d in (obs_dir, model_a_dir, model_b_dir):
        d.mkdir()

    years = (2021,)
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])
    steps = np.arange(1, 35)
    year = 2021

    times = pd.date_range(f"{year}-04-15", f"{year}-09-15", freq="D")
    obs_rain = np.zeros((len(times), 2, 2), dtype=float)
    onset_dt = pd.Timestamp(f"{year}-05-25")
    idx = times.get_loc(onset_dt)
    obs_rain[idx : idx + 5, :, :] = 10.0
    xr.Dataset(
        {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(obs_dir / f"{year}.nc")

    init_dates = momp_input.get_initialization_dates(
        year,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(year, 5, 1),
        end_date=(year, 6, 10),
    )

    rain_a = np.zeros((len(init_dates), 3, len(steps), 2, 2), dtype=float)
    rain_b = np.zeros((len(init_dates), 4, len(steps), 2, 2), dtype=float)
    for t_idx, init_dt in enumerate(init_dates):
        true_lead = (onset_dt - init_dt).days
        for m, offset in enumerate((-2, 0, 2)):
            lead = true_lead + offset
            if 1 <= lead <= 30:
                rain_a[t_idx, m, lead - 1 : lead + 3, :, :] = 10.0
        for m, offset in enumerate((6, 8, 10, 12)):
            lead = true_lead + offset
            if 1 <= lead <= 30:
                rain_b[t_idx, m, lead - 1 : lead + 3, :, :] = 10.0

    # Primary model uses custom dims & member labels [0, 1, 2]
    xr.Dataset(
        {"tp": (("fcst_init", "ens_id", "lead_day", "lat", "lon"), rain_a)},
        coords={
            "fcst_init": init_dates,
            "ens_id": np.array([0, 1, 2]),
            "lead_day": steps,
            "lat": lats,
            "lon": lons,
        },
    ).to_netcdf(model_a_dir / f"{year}.nc")

    # Reference model uses different custom dims & disjoint member labels [10, 20, 30, 40]
    xr.Dataset(
        {"pr": (("ref_init", "realization", "ref_step", "lat", "lon"), rain_b)},
        coords={
            "ref_init": init_dates,
            "realization": np.array([10, 20, 30, 40]),
            "ref_step": steps,
            "lat": lats,
            "lon": lons,
        },
    ).to_netcdf(model_b_dir / f"{year}.nc")

    bins = ((1, 5), (6, 10), (11, 15))
    kw = _score_kwargs(obs_dir, model_a_dir, "ModelB", model_b_dir, "pr", years, bins)
    kw["model_dims"] = {"init_time": "fcst_init", "member": "ens_id", "step": "lead_day"}
    kw["ref_model_dims"] = {"init_time": "ref_init", "member": "realization", "step": "ref_step"}
    # Explicit primary member subset [0, 1] does not exist in ModelB ([10, 20, 30, 40])
    kw["members"] = (0, 1)

    cache = skill.prepare_score_cache(**kw)
    assert (cache["_forecast_obs_df_all"]["total_members"] == 2).all()
    assert (cache["_ref_obs_df_all"]["total_members"] == 4).all()

    res_uncached = skill.create_score_results(**kw)
    res_cached = skill.create_score_results(**kw, **cache)
    assert res_uncached["BS"]["fair_brier_score"] == pytest.approx(res_cached["BS"]["fair_brier_score"])
    assert res_uncached["BS_ref"]["fair_brier_score"] == pytest.approx(res_cached["BS_ref"]["fair_brier_score"])


def test_deterministic_spatial_ref_model_uses_ref_model_dims(tmp_path):
    """Deterministic spatial_far_mr_mae_map overrides case.model_dims with ref_model_dims."""
    from momp.app.spatial_far_mr_mae import spatial_far_mr_mae_map

    obs_dir = tmp_path / "obs"
    model_a_dir = tmp_path / "model_a"
    model_b_dir = tmp_path / "model_b"
    out_dir = tmp_path / "out"
    for d in (obs_dir, model_a_dir, model_b_dir, out_dir):
        d.mkdir()

    year = 2021
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])
    steps = np.arange(1, 35)
    times = pd.date_range(f"{year}-04-15", f"{year}-09-15", freq="D")
    obs_rain = np.zeros((len(times), 2, 2), dtype=float)
    onset_dt = pd.Timestamp(f"{year}-05-25")
    idx = times.get_loc(onset_dt)
    obs_rain[idx : idx + 5, :, :] = 10.0
    xr.Dataset(
        {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(obs_dir / f"{year}.nc")

    init_dates = momp_input.get_initialization_dates(
        year,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(year, 5, 1),
        end_date=(year, 6, 10),
    )
    rain = np.zeros((len(init_dates), len(steps), 2, 2), dtype=float)
    for t_idx, init_dt in enumerate(init_dates):
        lead = (onset_dt - init_dt).days
        if 1 <= lead <= 30:
            rain[t_idx, lead - 1 : lead + 3, :, :] = 10.0

    xr.Dataset(
        {"tp": (("custom_init", "custom_step", "lat", "lon"), rain)},
        coords={"custom_init": init_dates, "custom_step": steps, "lat": lats, "lon": lons},
    ).to_netcdf(model_a_dir / f"{year}.nc")

    # Standard dims on ref model: inheriting custom_init/custom_step would fail with KeyError
    xr.Dataset(
        {"pr": (("init_time", "step", "lat", "lon"), rain)},
        coords={"init_time": init_dates, "step": steps, "lat": lats, "lon": lons},
    ).to_netcdf(model_b_dir / f"{year}.nc")

    cfg = SimpleNamespace(
        probabilistic=False,
        layout=("model", "verification_window"),
        model_list=("ModelA",),
        verification_window_list=((1, 15),),
        tolerance_days_list=(3,),
        day_bins=((1, 5), (6, 10), (11, 15)),
        model_dir_list=(str(model_a_dir),),
        model_var_list=("tp",),
        file_pattern_list=("{}.nc",),
        unit_cvt_list=(None,),
        model_dims_list=({"init_time": "custom_init", "step": "custom_step"},),
        members=None,
        years=(year,),
        years_clim=(year,),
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
        ref_model="ModelB",
        ref_model_var="pr",
        case_name=None,
        region="custom_test",
    )
    setting = Setting(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        ref_model_dir=str(model_b_dir),
        ref_model_file_pattern="{}.nc",
        ref_model_unit_cvt=None,
        ref_model_dims=None,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(year, 5, 1),
        end_date=(year, 6, 10),
        start_year_clim=year,
        end_year_clim=year,
        lat_min=9.0,
        lat_max=12.0,
        lon_min=39.0,
        lon_max=42.0,
        land_only=False,
        shp_only=False,
        MAE=True,
        FAR=True,
        MR=True,
        dir_out=str(out_dir),
        dir_fig=str(out_dir / "fig"),
        save_nc_spatial_far_mr_mae=False,
        save_nc_climatology=False,
        plot_spatial_far_mr_mae=False,
        plot_climatology_onset=False,
        plot_panel_heatmap_error=False,
        parallel=False,
    )

    results = spatial_far_mr_mae_map(cfg=cfg, setting=setting)
    assert "ModelA" in results
    assert "ModelB" in results


def test_bin_skill_score_cache_key_handles_ref_model_dims_dict(monkeypatch, tmp_path):
    """skill_score_in_bins hashes dict model_dims/ref_model_dims into cache_key and passes ref_model_dims."""
    cfg = SimpleNamespace(
        probabilistic=True,
        layout=("model", "verification_window"),
        model_list=("ModelA",),
        verification_window_list=((1, 15), (16, 30)),
        tolerance_days_list=(3, 3),
        day_bins=((1, 15), (16, 30)),
        model_dir_list=("model-dir",),
        model_var_list=("tp",),
        file_pattern_list=("{}.nc",),
        unit_cvt_list=(None,),
        model_dims_list=({"init_time": "fcst_init"},),
        members=(0, 1),
        years=(2021,),
        years_clim=(2021,),
        obs="obs",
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
        ref_model="ModelB",
        ref_model_var="pr",
        case_name=None,
        region=None,
    )
    setting = Setting(
        obs_dir="obs-dir",
        obs_file_pattern=("{}.nc",),
        ref_model_dir="ref-dir",
        ref_model_file_pattern="{}.nc",
        ref_model_unit_cvt=None,
        ref_model_dims={"init_time": "ref_init", "step": "ref_step"},
        date_filter_year=2024,
        init_days=(0,),
        start_date=(2021, 5, 1),
        end_date=(2021, 6, 10),
        BS=True,
        RPS=True,
        AUC=True,
        skill_score=True,
        dir_out=str(tmp_path),
        save_csv_score=False,
        plot_heatmap_bss_auc=False,
        plot_reliability=False,
        plot_panel_heatmap_skill=False,
        plot_bar_bss_rpss_auc=False,
        parallel=False,
    )

    prepared = []

    def fake_prepare(**kwargs):
        prepared.append(kwargs)
        return {"_forecast_obs_df_all": object(), "_ref_obs_df_all": object()}

    monkeypatch.setattr(bin_skill_score, "prepare_score_cache", fake_prepare)
    monkeypatch.setattr(
        bin_skill_score,
        "create_score_results",
        lambda **kwargs: {"forecast_obs_df": pd.DataFrame()},
    )
    monkeypatch.setattr(
        bin_skill_score,
        "format_score_results",
        lambda score_results: ({}, {}),
    )

    bin_skill_score.skill_score_in_bins(cfg=cfg, setting=setting)

    assert len(prepared) == 1
    assert prepared[0]["model_dims"] == {"init_time": "fcst_init"}
    assert prepared[0]["ref_model_dims"] == {"init_time": "ref_init", "step": "ref_step"}
