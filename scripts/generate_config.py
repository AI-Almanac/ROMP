"""
Generate a ROMP config.in from environment variables.

ROMP exec()s config.in as Python source, so every value is parsed into a
typed Python value first and written with repr(); no environment text is
ever spliced into the source.

Required env vars:
  ROMP_OBS_DIR          - path to observation NetCDF files
  ROMP_MODEL_DIR        - path to forecast model NetCDF files
  ROMP_MODEL_NAME       - model identifier (e.g. AIFS)
  ROMP_DIR_OUT          - output directory for CSVs / NetCDFs
  ROMP_DIR_FIG          - output directory for figures

Optional env vars (with defaults matching the demo config):
  ROMP_OBS              - observation dataset name (default: CHIRPS_IMERG)
  ROMP_OBS_FILE_PATTERN - file naming pattern (default: {}.nc)
  ROMP_OBS_VAR          - rainfall variable name in obs file (default: RAINFALL)
  ROMP_OBS_UNIT_CVT     - multiplier converting obs rainfall to mm (default: None)
  ROMP_MODEL_VAR        - rainfall variable name in forecast file (default: tp)
  ROMP_FILE_PATTERN     - forecast file naming pattern (default: {}.nc)
  ROMP_UNIT_CVT         - multiplier converting forecast rainfall to mm (default: None)
  ROMP_MODEL_DIMS       - JSON object naming the forecast file's dims, e.g.
                          {"init_time": "time", "step": "prediction_timedelta_daily"}
                          (default: None, infer from names)
  ROMP_REGION           - target region (default: Ethiopia)
  ROMP_NC_MASK          - path to land/region mask NetCDF (default: None)
  ROMP_LAND_ONLY        - True/False land-only mask filter (default: True)
  ROMP_SHP_ONLY         - True/False shapefile mask filter (default: True)
  ROMP_LAT_MIN          - custom region south bound (default: None)
  ROMP_LAT_MAX          - custom region north bound (default: None)
  ROMP_LON_MIN          - custom region west bound (default: None)
  ROMP_LON_MAX          - custom region east bound (default: None)
  ROMP_THRESH_FILE      - path to spatial threshold NetCDF (default: None)
  ROMP_THRESH_VAR       - threshold variable name in thresh_file (default: None)
  ROMP_WET_THRESHOLD    - scalar rainfall threshold mm (default: 20)
  ROMP_WET_INIT         - minimum wet day threshold mm (default: 1)
  ROMP_WET_SPELL        - wet spell length days (default: 3)
  ROMP_DRY_SPELL        - dry spell length days (default: 7)
  ROMP_DRY_EXTENT       - dry spell search window days (default: 0)
  ROMP_ONSET_RULE       - onset definition name from momp.stats.onset_rule (default: legacy)
  ROMP_ONSET_RULE_PARAMS- JSON dict of parameters for ROMP_ONSET_RULE (default: rule defaults)
  ROMP_ONSET_PERCENTAGE_THRESHOLD - ensemble consensus threshold in (0, 1] (default: 0.5)
  ROMP_MOK              - optional onset search start MM-DD (default: None)
  ROMP_FALLBACK_DATE    - optional fallback onset search start MM-DD (default: None)
  ROMP_START_DATE       - evaluation start as YYYY-MM-DD (default: 2019-05-01)
  ROMP_END_DATE         - evaluation end as YYYY-MM-DD (default: 2024-07-31)
  ROMP_YEARS            - optional comma-separated evaluation years (default: None)
  ROMP_START_YEAR_CLIM  - climatology start year (default: 1998)
  ROMP_END_YEAR_CLIM    - climatology end year (default: 2024)
  ROMP_YEARS_CLIM       - optional comma-separated climatology years (default: None)
  ROMP_VERIFICATION_WINDOW_LIST - space-sep start,end pairs (default: "1,15 16,30")
  ROMP_TOLERANCE_DAYS_LIST - comma-separated tolerance days (default: "3,5")
  ROMP_DAY_BINS         - space-sep start,end day bin pairs (default: 6x5-day bins)
  ROMP_MAX_FORECAST_DAY - max forecast lead day (default: 30)
  ROMP_PROBABILISTIC    - True/False (default: False)
  ROMP_MEMBERS          - All, member count (>= 2), start-end range, or comma-sep ints (default: All)
  ROMP_PARALLEL         - True/False (default: True)
  ROMP_REF_MODEL        - reference model name (default: climatology)
  ROMP_REF_MODEL_DIR    - reference model data dir (default: same as obs dir)
  ROMP_REF_MODEL_VAR    - reference model rainfall variable (default: same as ROMP_OBS_VAR)
  ROMP_REF_MODEL_FILE_PATTERN - reference model file pattern (default: same as ROMP_OBS_FILE_PATTERN)
  ROMP_REF_MODEL_UNIT_CVT - multiplier converting ref model rainfall to mm (default: None)
  ROMP_REF_MODEL_DIMS   - JSON object naming the reference model file's dims (default: None)
  ROMP_INIT_DAYS        - forecast init weekdays as comma-sep ints (0=Mon, default: 0,3)
  ROMP_DATE_FILTER_YEAR - reference year for init-day calendar alignment (default: start_date year)
"""

import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path


class ConfigError(ValueError):
    pass


def require(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise ConfigError(f"required environment variable {name} is not set")
    return val


def opt(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _parsed(name: str, default: str, parse):
    raw = opt(name, default)
    try:
        return parse(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name}={raw!r} is invalid: {exc}") from exc


def parse_date(val: str) -> tuple:
    dt = datetime.strptime(val, "%Y-%m-%d")
    return (dt.year, dt.month, dt.day)


def parse_number(val: str) -> int | float:
    try:
        return int(val)
    except ValueError:
        number = float(val)
    if not math.isfinite(number):
        raise ValueError("must be a finite number")
    return number


def parse_bool(val: str) -> bool:
    lowered = val.lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise ValueError("must be True or False")


def parse_int_tuple(val: str) -> tuple:
    values = tuple(int(part) for part in val.split(",") if part.strip())
    if not values:
        raise ValueError("must list at least one integer")
    return values


def optional_int_tuple(val: str) -> tuple[int, ...] | None:
    return parse_int_tuple(val) if val else None


def parse_pair_list(val: str) -> tuple[tuple[int, int], ...]:
    tokens = val.split()
    if not tokens:
        raise ValueError("must list at least one start,end pair")
    pairs = []
    for token in tokens:
        parts = token.split(",")
        if len(parts) != 2:
            raise ValueError(f"pair {token!r} must have format start,end")
        start, end = int(parts[0]), int(parts[1])
        if start >= end:
            raise ValueError(f"pair ({start}, {end}) must have start < end")
        pairs.append((start, end))
    return tuple(pairs)


def parse_onset_percentage_threshold(val: str) -> float:
    number = float(val)
    if not math.isfinite(number) or not (0.0 < number <= 1.0):
        raise ValueError("must be a finite number in (0, 1]")
    return number


def optional_month_day(val: str) -> tuple[int, int] | None:
    if not val:
        return None
    parts = val.split("-")
    if len(parts) != 2:
        raise ValueError("must have format MM-DD")
    dt = datetime.strptime(f"2001-{int(parts[0]):02d}-{int(parts[1]):02d}", "%Y-%m-%d")
    return (dt.month, dt.day)


def parse_members(val: str) -> str | int | tuple:
    if val.lower() == "all":
        return "All"
    if "," in val:
        values = parse_int_tuple(val)
        if len(set(values)) != len(values):
            raise ValueError("members must not contain duplicates")
        return values
    if "-" in val and not val.startswith("-"):
        start_str, end_str = val.split("-", 1)
        start, end = int(start_str), int(end_str)
        if start > end:
            raise ValueError(f"range start ({start}) must be <= end ({end})")
        return tuple(range(start, end + 1))
    count = int(val)
    if count < 2:
        raise ValueError("member count must be >= 2")
    return count


def optional_path(val: str) -> str | None:
    return val or None


def optional_str(val: str) -> str | None:
    return val or None


def optional_number(val: str) -> int | float | None:
    return parse_number(val) if val else None


MODEL_DIM_NAMES = frozenset({"init_time", "step", "member", "lat", "lon"})


def _reject_non_finite(constant: str):
    raise ValueError(f"non-finite JSON constant {constant!r} is not allowed")


def optional_json_object(val: str) -> dict | None:
    if not val:
        return None
    parsed = json.loads(val, parse_constant=_reject_non_finite)
    if not isinstance(parsed, dict):
        raise ValueError("must be a JSON object")
    return parsed


def parse_model_dims(val: str) -> dict | None:
    dims = optional_json_object(val)
    if dims is None:
        return None
    unknown = sorted(set(dims) - MODEL_DIM_NAMES)
    if unknown:
        raise ValueError(f"unknown dims {unknown}; expected some of {sorted(MODEL_DIM_NAMES)}")
    if not all(isinstance(name, str) and name for name in dims.values()):
        raise ValueError("file dim names must be non-empty strings")
    return dims


def config_values() -> dict:
    obs_dir = require("ROMP_OBS_DIR")
    model_dir = require("ROMP_MODEL_DIR")
    model_name = require("ROMP_MODEL_NAME")
    dir_out = require("ROMP_DIR_OUT")
    dir_fig = require("ROMP_DIR_FIG")

    obs_file_pat = opt("ROMP_OBS_FILE_PATTERN", "{}.nc")
    obs_var = opt("ROMP_OBS_VAR", "RAINFALL")
    start_date = _parsed("ROMP_START_DATE", "2019-05-01", parse_date)
    end_date = _parsed("ROMP_END_DATE", "2024-07-31", parse_date)
    date_filter_year = _parsed("ROMP_DATE_FILTER_YEAR", "", lambda v: int(v) if v else start_date[0])

    return {
        "project_name": "ROMP container run",
        "work_dir": dir_out,
        "pkg_dir": "/app",
        "layout": ("model", "verification_window"),
        "model_list": (model_name,),
        "obs": opt("ROMP_OBS", "CHIRPS_IMERG"),
        "obs_dir": obs_dir,
        "obs_file_pattern": (obs_file_pat,),
        "obs_var": obs_var,
        "obs_unit_cvt": _parsed("ROMP_OBS_UNIT_CVT", "", optional_number),
        "ref_model": opt("ROMP_REF_MODEL", "climatology"),
        "ref_model_dir": opt("ROMP_REF_MODEL_DIR", obs_dir),
        "ref_model_file_pattern": opt("ROMP_REF_MODEL_FILE_PATTERN", obs_file_pat),
        "ref_model_var": opt("ROMP_REF_MODEL_VAR", obs_var),
        "ref_model_unit_cvt": _parsed("ROMP_REF_MODEL_UNIT_CVT", "", optional_number),
        "ref_model_dims": _parsed("ROMP_REF_MODEL_DIMS", "", parse_model_dims),
        "model_dir_list": (model_dir,),
        "model_var_list": (opt("ROMP_MODEL_VAR", "tp"),),
        "unit_cvt_list": (_parsed("ROMP_UNIT_CVT", "", optional_number),),
        "file_pattern_list": (opt("ROMP_FILE_PATTERN", "{}.nc"),),
        "model_dims_list": (_parsed("ROMP_MODEL_DIMS", "", parse_model_dims),),
        "region": opt("ROMP_REGION", "Ethiopia"),
        "nc_mask": _parsed("ROMP_NC_MASK", "", optional_path),
        "land_only": _parsed("ROMP_LAND_ONLY", "True", parse_bool),
        "shp_only": _parsed("ROMP_SHP_ONLY", "True", parse_bool),
        "lat_min": _parsed("ROMP_LAT_MIN", "", optional_number),
        "lat_max": _parsed("ROMP_LAT_MAX", "", optional_number),
        "lon_min": _parsed("ROMP_LON_MIN", "", optional_number),
        "lon_max": _parsed("ROMP_LON_MAX", "", optional_number),
        "shpfile_dir": None,
        "polygon": False,
        "wet_init": _parsed("ROMP_WET_INIT", "1", parse_number),
        "wet_threshold": _parsed("ROMP_WET_THRESHOLD", "20", parse_number),
        "wet_spell": _parsed("ROMP_WET_SPELL", "3", int),
        "dry_threshold": 1,
        "dry_spell": _parsed("ROMP_DRY_SPELL", "7", int),
        "dry_extent": _parsed("ROMP_DRY_EXTENT", "0", int),
        "thresh_file": _parsed("ROMP_THRESH_FILE", "", optional_path),
        "thresh_var": _parsed("ROMP_THRESH_VAR", "", optional_str),
        "onset_percentage_threshold": _parsed(
            "ROMP_ONSET_PERCENTAGE_THRESHOLD", "0.5", parse_onset_percentage_threshold
        ),
        "onset_rule": opt("ROMP_ONSET_RULE", "legacy"),
        "onset_rule_params": _parsed("ROMP_ONSET_RULE_PARAMS", "", optional_json_object),
        "mok": _parsed("ROMP_MOK", "", optional_month_day),
        "fallback_date": _parsed("ROMP_FALLBACK_DATE", "", optional_month_day),
        "start_date": start_date,
        "end_date": end_date,
        "years": _parsed("ROMP_YEARS", "", optional_int_tuple),
        "start_year_clim": _parsed("ROMP_START_YEAR_CLIM", "1998", int),
        "end_year_clim": _parsed("ROMP_END_YEAR_CLIM", "2024", int),
        "years_clim": _parsed("ROMP_YEARS_CLIM", "", optional_int_tuple),
        "init_days": _parsed("ROMP_INIT_DAYS", "0,3", parse_int_tuple),
        "date_filter_year": date_filter_year,
        "verification_window_list": _parsed(
            "ROMP_VERIFICATION_WINDOW_LIST", "1,15 16,30", parse_pair_list
        ),
        "tolerance_days_list": _parsed("ROMP_TOLERANCE_DAYS_LIST", "3,5", parse_int_tuple),
        "max_forecast_day": _parsed("ROMP_MAX_FORECAST_DAY", "30", int),
        "day_bins": _parsed(
            "ROMP_DAY_BINS", "1,5 6,10 11,15 16,20 21,25 26,30", parse_pair_list
        ),
        "FAR": True,
        "MAE": True,
        "MR": True,
        "probabilistic": _parsed("ROMP_PROBABILISTIC", "False", parse_bool),
        "members": _parsed("ROMP_MEMBERS", "All", parse_members),
        "BS": True,
        "RPS": True,
        "AUC": True,
        "Reliability": True,
        "skill_score": True,
        "dir_out": dir_out,
        "dir_fig": dir_fig,
        "save_fig": True,
        "save_nc_spatial_far_mr_mae": True,
        "save_csv_score": True,
        "save_nc_climatology": True,
        "plot_spatial_far_mr_mae": True,
        "plot_heatmap_bss_auc": True,
        "plot_reliability": True,
        "plot_climatology_onset": True,
        "plot_panel_heatmap_error": True,
        "plot_panel_heatmap_skill": True,
        "plot_bar_bss_rpss_auc": True,
        "show_plot": False,
        "show_panel": False,
        "parallel": _parsed("ROMP_PARALLEL", "True", parse_bool),
        "debug": False,
    }


def render_config(values: dict) -> str:
    return "".join(f"{key} = {value!r}\n" for key, value in values.items())


def main():
    try:
        config = render_config(config_values())
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    output_path = os.environ.get("ROMP_CONFIG_PATH", "/tmp/romp_job.in")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(config)
    print(f"Config written to {output_path}")


if __name__ == "__main__":
    main()
