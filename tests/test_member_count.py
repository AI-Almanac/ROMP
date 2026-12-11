"""Tests for intuitive integer ensemble member count selection and validation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import momp.app.bin_skill_score as bin_skill_score
from momp.io.input import get_forecast_probabilistic_twice_weekly, get_initialization_dates
from momp.lib.control import select_member_labels, take_ensemble_members
from momp.lib.convention import Setting
from momp.stats.detect import compute_onset_for_all_members


def _make_ensemble_da(member_coords):
    steps = np.arange(1, 13)
    rain = np.zeros((1, len(member_coords), len(steps), 1, 1), dtype=float)
    for idx in range(len(member_coords)):
        # Each member triggers onset on day (idx + 1)
        rain[0, idx, idx : idx + 3, 0, 0] = 10.0
    return xr.DataArray(
        rain,
        dims=("init_time", "member", "step", "lat", "lon"),
        coords={
            "init_time": [pd.Timestamp("2022-06-01")],
            "member": member_coords,
            "step": steps,
            "lat": [10.0],
            "lon": [40.0],
        },
    )


def test_take_ensemble_members_normalization_and_validation():
    assert take_ensemble_members(None) is None
    assert take_ensemble_members("All") is None
    assert take_ensemble_members("all") is None
    assert take_ensemble_members(11) == 11
    assert take_ensemble_members("11") == 11
    assert take_ensemble_members((0, 2, 4)) == (0, 2, 4)
    assert take_ensemble_members([1, 3, 5]) == (1, 3, 5)
    assert take_ensemble_members("0-4") == (0, 1, 2, 3, 4)

    for bad in (0, 1, -3, "0", "1", "-2"):
        with pytest.raises(ValueError):
            take_ensemble_members(bad)

    with pytest.raises(TypeError):
        take_ensemble_members(True)

    with pytest.raises(ValueError):
        take_ensemble_members("5-2")

    for dup in ((0, 0), [1, 1], (0, 2, 0)):
        with pytest.raises(ValueError, match="members must not contain duplicates"):
            take_ensemble_members(dup)


@pytest.mark.parametrize("member_coords", [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
def test_select_member_labels_count_and_explicit_modes(member_coords):
    # Count selects first N members regardless of 0-based vs 1-based coords
    assert select_member_labels(member_coords, 3) == tuple(member_coords[:3])
    assert select_member_labels(member_coords, "3") == tuple(member_coords[:3])
    assert select_member_labels(member_coords, "All") == tuple(member_coords)
    assert select_member_labels(member_coords, None) == tuple(member_coords)
    assert select_member_labels(member_coords, (member_coords[1], member_coords[3])) == (
        member_coords[1],
        member_coords[3],
    )

    with pytest.raises(ValueError):
        select_member_labels(member_coords, 1)

    with pytest.raises(ValueError):
        select_member_labels(member_coords, 6)

    with pytest.raises(ValueError):
        select_member_labels(member_coords, (99,))

    with pytest.raises(ValueError, match="members must not contain duplicates"):
        select_member_labels(member_coords, (member_coords[0], member_coords[0]))

    with pytest.raises(ValueError, match="members must not contain duplicates"):
        select_member_labels(member_coords, [member_coords[1], member_coords[1]])


@pytest.mark.parametrize("member_coords", [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
def test_compute_onset_for_all_members_with_int_count(member_coords):
    p_model = _make_ensemble_da(member_coords)
    onset_da = xr.DataArray(
        np.array([["2022-06-20"]], dtype="datetime64[ns]"),
        dims=("lat", "lon"),
        coords={"lat": [10.0], "lon": [40.0]},
    )
    kw = dict(
        wet_init=1.0,
        wet_spell=3,
        dry_spell=0,
        dry_threshold=1.0,
        dry_extent=0,
        onset_percentage_threshold=0.5,
        max_forecast_day=10,
        mok=None,
        end_date=(2022, 8, 31),
    )

    onset_df, mean_df = compute_onset_for_all_members(p_model, 20.0, onset_da, members=3, **kw)
    assert sorted(onset_df["member"].unique().tolist()) == member_coords[:3]
    assert mean_df["total_members"].iloc[0] == 3

    # Explicit tuple & "All" preserved
    onset_explicit, _ = compute_onset_for_all_members(
        p_model, 20.0, onset_da, members=(member_coords[0], member_coords[4]), **kw
    )
    assert sorted(onset_explicit["member"].unique().tolist()) == [member_coords[0], member_coords[4]]

    onset_all, _ = compute_onset_for_all_members(p_model, 20.0, onset_da, members="All", **kw)
    assert sorted(onset_all["member"].unique().tolist()) == member_coords

    # Invalid counts raise ValueError
    with pytest.raises(ValueError):
        compute_onset_for_all_members(p_model, 20.0, onset_da, members=1, **kw)
    with pytest.raises(ValueError):
        compute_onset_for_all_members(p_model, 20.0, onset_da, members=10, **kw)


def test_input_loader_and_bin_skill_score_accept_int_member_count(tmp_path):
    obs_dir = tmp_path / "obs"
    model_dir = tmp_path / "model"
    out_dir = tmp_path / "out"
    obs_dir.mkdir()
    model_dir.mkdir()

    year = 2022
    lats = np.array([10.0, 11.0])
    lons = np.array([40.0, 41.0])
    times = pd.date_range(f"{year}-04-15", f"{year}-09-15", freq="D")
    obs_rain = np.zeros((len(times), 2, 2), dtype=float)
    obs_rain[times.get_loc(pd.Timestamp(f"{year}-05-25")) : times.get_loc(pd.Timestamp(f"{year}-05-25")) + 5] = 10.0
    xr.Dataset(
        {"RAINFALL": (("time", "lat", "lon"), obs_rain)},
        coords={"time": times, "lat": lats, "lon": lons},
    ).to_netcdf(obs_dir / f"{year}.nc")

    init_dates = get_initialization_dates(
        year, date_filter_year=2024, init_days=(0, 3), start_date=(year, 5, 1), end_date=(year, 6, 10)
    )
    steps = np.arange(1, 25)
    # 1-based member coordinates [1, 2, 3, 4, 5]
    fcst_rain = np.zeros((len(init_dates), 5, len(steps), 2, 2), dtype=float)
    for t_idx, init_dt in enumerate(init_dates):
        lead = (pd.Timestamp(f"{year}-05-25") - init_dt).days
        if 1 <= lead <= 15:
            fcst_rain[t_idx, :, lead - 1 : lead + 3, :, :] = 10.0

    xr.Dataset(
        {"tp": (("init_time", "member", "step", "lat", "lon"), fcst_rain)},
        coords={
            "init_time": init_dates,
            "member": np.array([1, 2, 3, 4, 5]),
            "step": steps,
            "lat": lats,
            "lon": lons,
        },
    ).to_netcdf(model_dir / f"{year}.nc")

    # Loader selects first 3 members ([1, 2, 3])
    loaded = get_forecast_probabilistic_twice_weekly(
        year,
        model_dir=str(model_dir),
        model_var="tp",
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(year, 5, 1),
        end_date=(year, 6, 10),
        unit_cvt=None,
        file_pattern="{}.nc",
        members=3,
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
    )
    assert loaded.member.values.tolist() == [1, 2, 3]

    # End-to-end skill_score_in_bins with members=3 (exercises cache_key with int!)
    cfg = SimpleNamespace(
        probabilistic=True,
        layout=("model", "verification_window"),
        model_list=("IntMemModel",),
        verification_window_list=((1, 15),),
        tolerance_days_list=(3,),
        day_bins=((1, 5), (6, 10), (11, 15)),
        model_dir_list=(str(model_dir),),
        model_var_list=("tp",),
        file_pattern_list=("{}.nc",),
        unit_cvt_list=(None,),
        members=3,
        years=(2022,),
        years_clim=(2022,),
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
        max_forecast_day=15,
        ref_model="IntMemModel",
        ref_model_var="tp",
        case_name=None,
        region="custom_test",
    )
    setting = Setting(
        obs_dir=str(obs_dir),
        obs_file_pattern=("{}.nc",),
        ref_model_dir=str(model_dir),
        ref_model_file_pattern="{}.nc",
        ref_model_unit_cvt=None,
        date_filter_year=2024,
        init_days=(0, 3),
        start_date=(2022, 5, 1),
        end_date=(2022, 6, 10),
        start_year_clim=2022,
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
        dir_out=str(out_dir),
        dir_fig=str(out_dir / "fig"),
        save_csv_score=True,
        save_nc_spatial_far_mr_mae=False,
        parallel=False,
    )
    bin_skill_score.skill_score_in_bins(cfg=cfg, setting=setting)
    assert (out_dir / "overall_skill_scores_IntMemModel_1-15.csv").exists()
