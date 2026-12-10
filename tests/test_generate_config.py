"""generate_config.py turns ROMP_* env vars into a config.in that ROMP exec()s."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "generate_config.py"
PAYLOAD = "__import__('pathlib').Path({marker!r}).touch()"


def _generate(tmp_path: Path, **env: str) -> subprocess.CompletedProcess:
    required = {
        "ROMP_OBS_DIR": str(tmp_path / "obs"),
        "ROMP_MODEL_DIR": str(tmp_path / "model"),
        "ROMP_MODEL_NAME": "fuxi",
        "ROMP_DIR_OUT": str(tmp_path / "out"),
        "ROMP_DIR_FIG": str(tmp_path / "fig"),
        "ROMP_CONFIG_PATH": str(tmp_path / "config.in"),
    }
    clean = {k: v for k, v in os.environ.items() if not k.startswith("ROMP_")}
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        env={**clean, **required, **env},
        capture_output=True,
        text=True,
    )


def _string_values(config: dict) -> set:
    values = (v if isinstance(v, tuple) else (v,) for v in config.values())
    return {item for group in values for item in group if isinstance(item, str)}


def _exec_config(tmp_path: Path) -> dict:
    namespace: dict = {}
    exec((tmp_path / "config.in").read_text(), {}, namespace)
    return namespace


def test_defaults_produce_the_demo_config(tmp_path):
    assert _generate(tmp_path).returncode == 0

    config = _exec_config(tmp_path)

    assert config["model_list"] == ("fuxi",)
    assert config["start_date"] == (2019, 5, 1)
    assert config["init_days"] == (0, 3)
    assert config["members"] == "All"
    assert config["probabilistic"] is False
    assert config["nc_mask"] is None
    assert config["wet_threshold"] == 20
    assert config["obs_unit_cvt"] is None
    assert config["ref_model_unit_cvt"] is None
    assert config["ref_model_dims"] is None
    assert config["ref_model_var"] == "RAINFALL"
    assert config["ref_model_file_pattern"] == "{}.nc"
    assert config["years"] is None
    assert config["years_clim"] is None
    assert config["verification_window_list"] == ((1, 15), (16, 30))
    assert config["tolerance_days_list"] == (3, 5)
    assert config["day_bins"] == ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30))
    assert config["onset_percentage_threshold"] == 0.5
    assert config["mok"] is None
    assert config["fallback_date"] is None
    assert config["thresh_var"] is None
    assert config["land_only"] is True
    assert config["shp_only"] is True
    assert config["lat_min"] is None
    assert config["lat_max"] is None
    assert config["lon_min"] is None
    assert config["lon_max"] is None


def test_job_settings_are_parsed_into_typed_values(tmp_path):
    result = _generate(
        tmp_path,
        ROMP_INIT_DAYS="2, 5",
        ROMP_MEMBERS="0,1,2",
        ROMP_WET_THRESHOLD="25.0",
        ROMP_PROBABILISTIC="True",
        ROMP_NC_MASK="/data/masks/ethiopia mask.nc",
        ROMP_DATE_FILTER_YEAR="2020",
    )
    assert result.returncode == 0

    config = _exec_config(tmp_path)

    assert config["init_days"] == (2, 5)
    assert config["members"] == (0, 1, 2)
    assert config["wet_threshold"] == 25.0
    assert config["probabilistic"] is True
    assert config["nc_mask"] == "/data/masks/ethiopia mask.nc"
    assert config["date_filter_year"] == 2020


@pytest.mark.parametrize(
    "name",
    [
        "ROMP_OBS_VAR",
        "ROMP_MODEL_NAME",
        "ROMP_FILE_PATTERN",
        "ROMP_NC_MASK",
        "ROMP_REGION",
        "ROMP_ONSET_RULE",
        "ROMP_REF_MODEL_VAR",
        "ROMP_REF_MODEL_FILE_PATTERN",
        "ROMP_THRESH_VAR",
    ],
)
def test_text_settings_stay_inert_strings(tmp_path, name):
    marker = tmp_path / "executed"
    value = f'x"\n{PAYLOAD.format(marker=str(marker))}\n"'
    assert _generate(tmp_path, **{name: value}).returncode == 0

    config = _exec_config(tmp_path)

    assert not marker.exists()
    assert value in _string_values(config)


@pytest.mark.parametrize(
    "name",
    [
        "ROMP_INIT_DAYS",
        "ROMP_MEMBERS",
        "ROMP_START_DATE",
        "ROMP_WET_THRESHOLD",
        "ROMP_DRY_SPELL",
        "ROMP_PROBABILISTIC",
        "ROMP_PARALLEL",
        "ROMP_UNIT_CVT",
        "ROMP_OBS_UNIT_CVT",
        "ROMP_REF_MODEL_UNIT_CVT",
        "ROMP_REF_MODEL_DIMS",
        "ROMP_MODEL_DIMS",
        "ROMP_ONSET_RULE_PARAMS",
        "ROMP_YEARS",
        "ROMP_YEARS_CLIM",
        "ROMP_VERIFICATION_WINDOW_LIST",
        "ROMP_TOLERANCE_DAYS_LIST",
        "ROMP_DAY_BINS",
        "ROMP_ONSET_PERCENTAGE_THRESHOLD",
        "ROMP_MOK",
        "ROMP_FALLBACK_DATE",
        "ROMP_LAND_ONLY",
        "ROMP_SHP_ONLY",
        "ROMP_LAT_MIN",
        "ROMP_LAT_MAX",
        "ROMP_LON_MIN",
        "ROMP_LON_MAX",
    ],
)
def test_non_text_settings_that_are_not_values_are_rejected(tmp_path, name):
    marker = tmp_path / "executed"
    value = f"0) or {PAYLOAD.format(marker=str(marker))} or (1"

    result = _generate(tmp_path, **{name: value})

    assert result.returncode == 1
    assert name in result.stderr
    assert not (tmp_path / "config.in").exists()
    assert not marker.exists()


def test_model_unit_conversion_and_dims_reach_the_per_model_lists(tmp_path):
    result = _generate(
        tmp_path,
        ROMP_UNIT_CVT="1000",
        ROMP_MODEL_DIMS='{"init_time": "time", "step": "prediction_timedelta_daily"}',
    )
    assert result.returncode == 0

    config = _exec_config(tmp_path)

    assert config["unit_cvt_list"] == (1000,)
    assert config["model_dims_list"] == (
        {"init_time": "time", "step": "prediction_timedelta_daily"},
    )


def test_model_dims_default_to_name_inference(tmp_path):
    assert _generate(tmp_path).returncode == 0

    config = _exec_config(tmp_path)

    assert config["unit_cvt_list"] == (None,)
    assert config["model_dims_list"] == (None,)


def test_onset_rule_and_params_reach_the_config(tmp_path):
    result = _generate(
        tmp_path,
        ROMP_ONSET_RULE="two_stage",
        ROMP_ONSET_RULE_PARAMS='{"stage1_mm": 12, "inclusive": false}',
    )
    assert result.returncode == 0

    config = _exec_config(tmp_path)

    assert config["onset_rule"] == "two_stage"
    assert config["onset_rule_params"] == {"stage1_mm": 12, "inclusive": False}


def test_onset_rule_defaults_to_legacy_at_rule_defaults(tmp_path):
    assert _generate(tmp_path).returncode == 0

    config = _exec_config(tmp_path)

    assert config["onset_rule"] == "legacy"
    assert config["onset_rule_params"] is None


@pytest.mark.parametrize(
    "value", ['["time"]', '{"valid_time": "time"}', '{"init_time": ""}']
)
def test_malformed_model_dims_are_rejected(tmp_path, value):
    result = _generate(tmp_path, ROMP_MODEL_DIMS=value)

    assert result.returncode == 1
    assert "ROMP_MODEL_DIMS" in result.stderr


def test_all_new_env_vars_are_parsed_into_typed_values(tmp_path):
    result = _generate(
        tmp_path,
        ROMP_OBS_VAR="precip",
        ROMP_OBS_FILE_PATTERN="obs_{}.nc",
        ROMP_OBS_UNIT_CVT="86400",
        ROMP_REF_MODEL="IFS",
        ROMP_REF_MODEL_VAR="tp_ref",
        ROMP_REF_MODEL_FILE_PATTERN="ifs_{}.nc",
        ROMP_REF_MODEL_UNIT_CVT="1000.0",
        ROMP_REF_MODEL_DIMS='{"init_time": "time", "step": "lead"}',
        ROMP_YEARS="2020,2022,2024",
        ROMP_YEARS_CLIM="2000,2005,2010",
        ROMP_VERIFICATION_WINDOW_LIST="1,15 16,30 31,45",
        ROMP_TOLERANCE_DAYS_LIST="3,5,7",
        ROMP_DAY_BINS="1,7 8,14 15,21",
        ROMP_ONSET_PERCENTAGE_THRESHOLD="0.65",
        ROMP_MOK="06-02",
        ROMP_FALLBACK_DATE="05-01",
        ROMP_THRESH_VAR="MWset",
        ROMP_LAND_ONLY="False",
        ROMP_SHP_ONLY="False",
        ROMP_LAT_MIN="3.5",
        ROMP_LAT_MAX="15.0",
        ROMP_LON_MIN="33",
        ROMP_LON_MAX="48.25",
    )
    assert result.returncode == 0, result.stderr

    config = _exec_config(tmp_path)
    assert config["obs_unit_cvt"] == 86400
    assert config["ref_model_var"] == "tp_ref"
    assert config["ref_model_file_pattern"] == "ifs_{}.nc"
    assert config["ref_model_unit_cvt"] == 1000.0
    assert config["ref_model_dims"] == {"init_time": "time", "step": "lead"}
    assert config["years"] == (2020, 2022, 2024)
    assert config["years_clim"] == (2000, 2005, 2010)
    assert config["verification_window_list"] == ((1, 15), (16, 30), (31, 45))
    assert config["tolerance_days_list"] == (3, 5, 7)
    assert config["day_bins"] == ((1, 7), (8, 14), (15, 21))
    assert config["onset_percentage_threshold"] == pytest.approx(0.65)
    assert config["mok"] == (6, 2)
    assert config["fallback_date"] == (5, 1)
    assert config["thresh_var"] == "MWset"
    assert config["land_only"] is False
    assert config["shp_only"] is False
    assert config["lat_min"] == 3.5
    assert config["lat_max"] == 15.0
    assert config["lon_min"] == 33
    assert config["lon_max"] == 48.25


def test_ref_model_var_and_pattern_inherit_from_obs_by_default(tmp_path):
    result = _generate(
        tmp_path,
        ROMP_OBS_VAR="pr_obs",
        ROMP_OBS_FILE_PATTERN="chirps_{}.nc",
    )
    assert result.returncode == 0

    config = _exec_config(tmp_path)
    assert config["ref_model_var"] == "pr_obs"
    assert config["ref_model_file_pattern"] == "chirps_{}.nc"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("All", "All"),
        ("all", "All"),
        ("11", 11),
        ("0-4", (0, 1, 2, 3, 4)),
        ("0,2,5", (0, 2, 5)),
    ],
)
def test_members_env_var_supports_count_range_tuple_and_all(tmp_path, raw, expected):
    result = _generate(tmp_path, ROMP_MEMBERS=raw)
    assert result.returncode == 0, result.stderr
    assert _exec_config(tmp_path)["members"] == expected


@pytest.mark.parametrize(
    "env",
    [
        {"ROMP_MEMBERS": "0"},
        {"ROMP_MEMBERS": "1"},
        {"ROMP_MEMBERS": "-5"},
        {"ROMP_MEMBERS": "5-2"},
        {"ROMP_MEMBERS": "0,0"},
        {"ROMP_MEMBERS": "1,2,1"},
        {"ROMP_ONSET_PERCENTAGE_THRESHOLD": "0"},
        {"ROMP_ONSET_PERCENTAGE_THRESHOLD": "-0.1"},
        {"ROMP_ONSET_PERCENTAGE_THRESHOLD": "1.2"},
        {"ROMP_ONSET_PERCENTAGE_THRESHOLD": "nan"},
        {"ROMP_ONSET_RULE_PARAMS": '{"threshold": NaN}'},
        {"ROMP_ONSET_RULE_PARAMS": '{"threshold": Infinity}'},
        {"ROMP_ONSET_RULE_PARAMS": '{"threshold": -Infinity}'},
        {"ROMP_MOK": "13-01"},
        {"ROMP_MOK": "02-29"},
        {"ROMP_MOK": "02-30"},
        {"ROMP_FALLBACK_DATE": "02-29"},
        {"ROMP_FALLBACK_DATE": "not-a-date"},
        {"ROMP_VERIFICATION_WINDOW_LIST": "15,1"},
        {"ROMP_VERIFICATION_WINDOW_LIST": "1,5,10"},
        {"ROMP_DAY_BINS": "10,10"},
    ],
)
def test_invalid_new_env_var_values_are_rejected(tmp_path, env):
    result = _generate(tmp_path, **env)
    assert result.returncode == 1
    assert not (tmp_path / "config.in").exists()
