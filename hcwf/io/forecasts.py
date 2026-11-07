"""Reading a model's forecasts: one year of inits at a time, or one file onto evaluation units.

`load_forecast` reads a year onto grid cells and `UnitForecast` one file onto evaluation units. The inits, the leads the
onset rule reads, the members asked for and the region's box are selected on the lazy array before any data is
decoded; the cell mask and the unit conversion are then applied in place on the one array that was read.
`select_leads` and `select_members` are the lead-day and member selections of both readers. The files are located
and opened by `hcwf.io.stores`; `hcwf.io.thresholds` uses `load_forecast` and `ingest_forecast` for thresholds
computed from the model's own forecasts.
"""
from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from hcwf.cache import memo
from hcwf.config.datasets import is_zarr
from hcwf.config.model import NO_SELECTION
from hcwf.config.onset import forecast_reach
from hcwf.io.stores import forecast_sources, open_forecast
from hcwf.onset.ingest import IngestInfo, ingest_forecast_info
from hcwf.parallel import reader_count
from hcwf.references.kde import season_years
from hcwf.spatial.onto_units import declared_scale, read_units, select_units
from hcwf.spatial.evalgrid import region_read
from hcwf.spatial.select import area_box, implicit_keep, scale_in_place
from hcwf.spatial.units import UnitsSpec

if TYPE_CHECKING:  # pragma: no cover
    from hcwf.config.model import (
        AreaSpec,
        EvaluationSpec,
        ModelSpec,
        OnsetOptions,
        Selection,
    )
    from hcwf.config.onset import OnsetSetup

__all__ = [
    "UnitForecast", "forecast_of", "forecast_year_bytes", "season_sources", "ingest_forecast", "init_dates",
    "initialization_dates",
]


log = logging.getLogger(__name__)


def steps_needed(max_forecast_day, onset: OnsetSetup | None):
    """Return the last lead day onset detection reads, or None if it can't be told.

    The largest day any requirement or veto of the compiled plan reads for the last candidate day
    ``max_forecast_day``, so loading never truncates what the rule reads.

    Parameters
    ----------
    max_forecast_day : int or str
        The last candidate onset day; anything but an ``int`` (for example ``"auto"``) gives None.
    onset : hcwf.config.onset.OnsetSetup or None
        The onset setup that says how far the rule reads.

    Returns
    -------
    int or None
        The last lead day to load, or None when ``max_forecast_day`` is not an integer.
    """
    if not isinstance(max_forecast_day, int):
        return None
    return max_forecast_day + forecast_reach(onset) - 1


@dataclass(frozen=True, eq=False)
class ForecastRead:
    """What reading a model's forecasts depends on, besides the year: the typed inputs of one call (see `load_forecast`)."""

    model: ModelSpec
    """The forecast source settings."""
    ev: EvaluationSpec
    """The evaluation settings."""
    area: AreaSpec
    """The region and mask settings."""
    options: OnsetOptions
    """The onset options."""
    select: Selection
    """The run's selection settings."""
    onset: OnsetSetup | None
    """The onset setup, which says which lead days the rule reads (None: all)."""
    dir_fig: object
    """The folder for mask figures."""
    ensemble: bool
    """Whether the forecasts have a member dimension."""
    readers: int = 1
    """The most processes one file's chunks may be decoded by (`hcwf.parallel.reader_count`); 1 reads in this process."""
    cells: bool = False
    """Read only the cells the run's masks keep, as one "cell" dimension (see `load_forecast`)."""


_reported_ingest = memo("io.forecasts.reported")
"""The forecast ingests already reported in the log this run: ``{(model, accumulation, resolution, boundary): True}``."""


def ingest_forecast(cube, onset, model, options, select=NO_SELECTION, source=None):
    """Normalise a model's forecast cube (already in mm) to `hcwf.onset.model.ForecastRain`.

    Uses the model's own ``accumulation`` (``"daily"``, ``"since_init"`` or ``"auto"``) and ``daily_boundary`` (the
    config's per-model values; ``"daily"`` when absent), so accumulated fields are differenced and sub-daily steps
    summed to days exactly as `hcwf.onset.ingest.ingest_forecast` does. How the days were made is logged once per model.

    Parameters
    ----------
    cube : xarray.DataArray
        The forecast in mm, dims ``(init_time, [member], lat, lon, step)``.
    onset : hcwf.config.onset.OnsetSetup
        The onset setup (``forecast_boundary`` and ``lead_label``).
    model : hcwf.config.model.ModelSpec
        The forecast source settings.
    options : hcwf.config.model.OnsetOptions
        The onset options, whose ingest settings are used.
    select : hcwf.config.model.Selection, default NO_SELECTION
        The run's selection settings (``check_units``).
    source : str, optional
        The label of the data; None uses the model's name.

    Returns
    -------
    hcwf.onset.model.ForecastRain
        The normalised forecast, with ``ingest_info`` set.
    """
    source = source or str(model.name or "forecast")
    accumulation = model.accumulation or "daily"
    boundary = model.daily_boundary or None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IngestInfo)
        forecast, info = ingest_forecast_info(cube, day_boundary=onset.forecast_boundary, lead_label=onset.lead_label,
                                              units="mm", source=source, accumulation=accumulation,
                                              daily_boundary=boundary,
                                              **options.ingest(True, None, check_units=select.check_units))
    forecast.ingest_info = info
    key = (str(model.name), info.accumulation, info.resolution, info.daily_boundary)
    if key not in _reported_ingest:
        _reported_ingest[key] = True
        text = f"{model.name or source}: accumulation {info.accumulation} [{info.accumulation_evidence}]; steps {info.resolution}"
        if info.daily_boundary:
            text += f"; days cut at {info.daily_boundary}"
        log.info(text + "".join(f"; {note}" for note in info.notes))
    return forecast


def init_dates(year, date_filter_year, init_days, start_date, end_date):
    """Return the initialization dates of a year.

    These are the days between ``start_date`` and ``end_date`` (month and day only) whose weekday in ``date_filter_year``
    is in ``init_days``, moved to ``year``.

    A window that crosses New Year (``end_date`` before ``start_date`` in the year, such as 1 October to 31 January) gives
    the dates from the start in ``year`` and those up to the end in ``year + 1``: it is the season of ``year``, the year it
    starts, and the weekdays of its part after New Year are counted in ``date_filter_year + 1``.

    Parameters
    ----------
    year : int
        The year of the result.
    date_filter_year : int
        The year in which the weekdays are counted.
    init_days : iterable of int
        The weekdays of the initializations (0 is Monday).
    start_date : sequence of int
        The first date: the elements after the first are the month and day.
    end_date : sequence of int
        The last date, in the same form.

    Returns
    -------
    pandas.DatetimeIndex
        The initialization dates in ``year``, ascending.
    """
    start_MMDD = tuple(start_date[1:])
    end_MMDD = tuple(end_date[1:])
    crossing = end_MMDD < start_MMDD

    start_date = datetime(date_filter_year, *start_MMDD)
    end_date = datetime(date_filter_year + crossing, *end_MMDD)
    date_range = pd.date_range(start_date, end_date, freq='D')

    filtered_dates = date_range[date_range.weekday.isin(init_days)]

    # Convert to the requested year (the part after New Year of a crossing window to the next one)
    filtered_dates_yr = pd.to_datetime([f'{year + (d.year - date_filter_year)}-{d.month:02d}-{d.day:02d}'
                                        for d in filtered_dates])

    return filtered_dates_yr


def initialization_dates(year, ev):
    """Return the initialization dates of ``year``.

    These are the days between ``ev.start_date`` and ``ev.end_date`` (month and day only) whose weekday in
    ``ev.date_filter_year`` is in ``ev.init_days`` (0 is Monday).

    Parameters
    ----------
    year : int
        The year of the result.
    ev : hcwf.config.model.EvaluationSpec
        The evaluation settings.

    Returns
    -------
    pandas.DatetimeIndex
        The dates (see `init_dates`).
    """
    return init_dates(year, ev.date_filter_year, ev.init_days, ev.start_date, ev.end_date)


def season_sources(year, model, select, dates) -> list:
    """Return what holds the forecasts of a season of ``year``: the year's sources and, for a crossing season, the next year's.

    A season crossing New Year (``dates`` reach into ``year + 1``, see `init_dates`) has its January issues in the
    file of the next year when files hold a calendar year each; a zarr store is one source. A next year without a file
    leaves the season as far as the year's files go.

    Parameters
    ----------
    year : int
        The season's year.
    model : hcwf.config.model.ModelSpec
        The forecast source.
    select : hcwf.config.model.Selection
        The run's selection settings (the files).
    dates : pandas.DatetimeIndex
        The issue dates of the season (`initialization_dates`).

    Returns
    -------
    list
        ``[None]`` for a zarr store, else the file paths of the year followed by those of the next year the season needs
        (`hcwf.io.stores.forecast_sources` raises ``FileNotFoundError`` when the year itself has none).
    """
    sources = forecast_sources(year, model.dir, model.file_pattern, select.model_paths, select.model_files_years)
    if sources != [None] and (dates.year > year).any():
        try:
            following = forecast_sources(year + 1, model.dir, model.file_pattern, select.model_paths,
                                         select.model_files_years)
        except FileNotFoundError:
            return sources
        sources = sources + [path for path in following if path not in sources]
    return sources


def _forecast_on_units(da, spec: UnitsSpec, keep_ids, unit_cvt):
    """Return the selected issues of a forecast variable on the run's evaluation units.

    The units are those of the observations (their ids, as the same specification builds them for this source), the
    millimetre factor is the file's declared unit or ``unit_cvt`` (as `UnitForecast` reads it).

    Parameters
    ----------
    da : xarray.DataArray
        The forecast variable, already restricted to the issues, leads and members wanted.
    spec : hcwf.spatial.units.UnitsSpec
        How the cells turn into units.
    keep_ids : collection of str, optional
        The unit ids to keep; None keeps all.
    unit_cvt : float or str, optional
        The factor to millimetres when the file does not declare its unit.

    Returns
    -------
    xarray.DataArray
        The rain on units, dims ``(init_time, [member], unit, step)``.
    """
    units, positions = select_units(da, spec, keep_ids)
    out = read_units(da, spec, units, positions, block_dim="init_time", scale=declared_scale(da, unit_cvt))
    return out.transpose("init_time", *[d for d in ("member", "unit", "step") if d in out.dims])


def _load_forecast(year, read: ForecastRead):
    """Read one year of forecasts as a loaded DataArray in mm, reading only what the run needs.

    Inits, leads (up to what the onset rule reads), members and the region's box are selected on the lazy array;
    the selection is read once, the cell mask and the unit conversion (``x * unit_cvt``, in float32 as before) are
    applied in place on it. The file's step 0, if present, is dropped. A year listed in several files
    (``select.model_paths``) is read file by file and joined along ``init_time``.

    Parameters
    ----------
    year : int
        The year to read.
    read : ForecastRead
        The typed inputs of the forecast reading.

    Returns
    -------
    xarray.DataArray
        The precipitation in mm, dims ``(init_time, [member], lat, lon, step)`` (or with a ``cell`` dimension, or
        ``unit`` for evaluation units; see `load_forecast`).

    Raises
    ------
    KeyError
        A file has no ``step`` dimension.
    ValueError
        No file has a wanted initialization time.
    """
    model, ev, select = read.model, read.ev, read.select
    dates = initialization_dates(year, ev)
    sources = season_sources(year, model, select, dates)
    spec = model.units
    parts = []
    for file_path in sources:
        ds, close = open_forecast(year, model.dir, model.file_pattern, read.ensemble, model.dims_map(), dates,
                                   file_path, multi=len(sources) > 1)
        if ds is None:
            continue
        try:
            if 'step' not in ds.dims:
                raise KeyError("'step' dimension not found in dataset")
            # Onset detection reads no further than this lead day, so loading the rest only costs memory.
            ds = select_leads(ds, None, steps_needed(ev.max_forecast_day, read.onset))
            if read.ensemble and ev.members:
                ds = select_members(ds, ev.members)
            if spec is not None:   # evaluation units: the rain is averaged onto them as it is read
                parts.append(_forecast_on_units(ds[model.var], spec, select.keep_unit_ids, model.unit_cvt))
                continue
            parts.append(region_read(ds, model.var, area=read.area, select=select, source=model.name,
                                     read_by="init_time", dataset_name=str(model.name or "model"),
                                     dir_fig=read.dir_fig, readers=read.readers, skip_masked=True,
                                     compact=read.cells))
        finally:
            close()
    if not parts:
        raise ValueError(f"No matching initialization times found for year {year}")
    da = parts[0] if len(parts) == 1 else xr.concat(parts, dim="init_time").sortby("init_time")
    if (dates.year > year).any() and len(parts) > 1:   # a crossing season: a January issue may be in two files
        _, first = np.unique(da["init_time"].values, return_index=True)
        da = da.isel(init_time=first)
    return da if spec is not None else scale_in_place(da, model.unit_cvt)   # units are scaled as they are averaged


def load_forecast(year, model, ev, area, options, onset, *, ensemble, select=NO_SELECTION, dir_fig=None, readers=1,
                  cells=False):
    """Load a model's forecasts of one year: the twice-weekly initializations between the start and end dates.

    Filters for the init days (0 is Monday) of ``ev.date_filter_year``. The forecast file is expected to be named
    ``model.file_pattern.format(year)`` in ``model.dir`` (or ``model.dir`` is a zarr store of all years, or
    ``select.model_paths`` lists the files, any number per year) with the variable ``model.var``, daily accumulated
    rainfall with dimensions ``(init_time, [member], lat, lon, step)``. With ``ensemble`` the members ``ev.members`` are
    selected before the read. ``onset`` says which lead days the onset rule reads (the rest are not loaded); ``options`` is
    the run's reading options (the ingest takes them: see `ingest_forecast`). A big file is decoded by up to
    ``readers`` processes at once. With ``cells`` a gridded read of a region whose masks drop cells keeps only the kept
    ones: the array then has the dims ``(init_time, [member], step, cell)`` with the cells' lat and lon as
    coordinates over ``cell``, and ``cell`` holds their position in the region's box (see
    `hcwf.spatial.select.load_blocks`); the onset detection takes either form.

    Parameters
    ----------
    year : int
        The year to load.
    model : hcwf.config.model.ModelSpec
        The forecast source settings.
    ev : hcwf.config.model.EvaluationSpec
        The evaluation settings.
    area : hcwf.config.model.AreaSpec
        The region and mask settings.
    options : hcwf.config.model.OnsetOptions
        The onset options.
    onset : hcwf.config.onset.OnsetSetup or None
        The onset setup, which says which lead days to load; None loads all.
    ensemble : bool
        Whether the forecasts have a member dimension.
    select : hcwf.config.model.Selection, default NO_SELECTION
        The run's selection settings.
    dir_fig : str or pathlib.Path, optional
        The folder for mask figures.
    readers : int, default 1
        The most processes that decode one file's chunks.
    cells : bool, default False
        Read only the cells the masks keep.

    Returns
    -------
    xarray.DataArray
        The precipitation in mm, read once with the region, inits and leads selected first.
    """
    return _load_forecast(year, ForecastRead(model, ev, area, options, select, onset, dir_fig, ensemble, readers, cells))


def forecast_of(year, rc, model, *, ensemble, select=NO_SELECTION, cells=False):
    """Call `load_forecast` with the settings of a run for the source ``model``.

    Parameters
    ----------
    year : int
        The year to load.
    rc : hcwf.config.model.RunConfig
        The run configuration.
    model : hcwf.config.model.ModelSpec
        The forecast source.
    ensemble : bool
        Whether the forecasts have a member dimension.
    select : hcwf.config.model.Selection, default NO_SELECTION
        The run's selection settings.
    cells : bool, default False
        Read only the cells the masks keep.

    Returns
    -------
    xarray.DataArray
        The precipitation in mm (see `load_forecast`).
    """
    steps = rc.onset if isinstance(rc.evaluation.max_forecast_day, int) else None
    return load_forecast(year, model, rc.evaluation, rc.area, rc.onset_options, steps, ensemble=ensemble,
                         select=select, dir_fig=rc.output.figure_dir, readers=reader_count(rc.parallel), cells=cells)


def forecast_grid(year, model, area, select=NO_SELECTION, *, ensemble=False):
    """Return the cells of the model's files inside the region's box, from the file's coordinates alone.

    Nothing of the rainfall is read.

    Parameters
    ----------
    year : int
        The year whose file is looked at.
    model : hcwf.config.model.ModelSpec
        The forecast source.
    area : hcwf.config.model.AreaSpec
        The region.
    select : hcwf.config.model.Selection, default NO_SELECTION
        The run's selection settings (the files).
    ensemble : bool, default False
        Whether the forecasts have a member dimension.

    Returns
    -------
    dict of str to numpy.ndarray
        The ``lat`` (ascending) and ``lon`` coordinate values of the box.
    """
    sources = forecast_sources(year, model.dir, model.file_pattern, select.model_paths, select.model_files_years)
    ds, close = open_forecast(year, model.dir, model.file_pattern, ensemble, model.dims_map(), None, sources[0],
                              multi=len(sources) > 1)
    try:
        box = area_box(ds[[model.var]], area)
        return {name: np.asarray(box[name].values) for name in ("lat", "lon")}
    finally:
        close()


_YEAR_FACTOR = 4
"""Peak memory of detecting a year, as a multiple of its forecast cells' float32 values.

It covers the cube, its tenths and flags, the engine's tables and the tables of the year (measured on the India and
Ethiopia benchmark slices)."""
_YEAR_BASE = 512 * 2**20
"""What a worker holds beside the forecast: the interpreter and libraries, the year's observations, the thresholds."""


def forecast_year_bytes(year, rc, model, *, ensemble, select=NO_SELECTION) -> int | None:
    """Estimate the peak memory of one worker reading and detecting ``year`` of ``model``'s forecasts.

    Looks at the selection only (inits, leads, members, the region's box and the cells its masks keep), reads no data.

    Parameters
    ----------
    year : int
        The year to size.
    rc : hcwf.config.model.RunConfig
        The run configuration.
    model : hcwf.config.model.ModelSpec
        The forecast source.
    ensemble : bool
        Whether the forecasts have a member dimension.
    select : hcwf.config.model.Selection, default NO_SELECTION
        The run's selection settings.

    Returns
    -------
    int or None
        The estimate in bytes (4 bytes times `_YEAR_FACTOR` per value, plus `_YEAR_BASE`), or None if the file cannot
        be looked at (the worker count is then the cores').
    """
    try:
        steps = rc.onset if isinstance(rc.evaluation.max_forecast_day, int) else None
        sources = forecast_sources(year, model.dir, model.file_pattern, select.model_paths, select.model_files_years)
        ds, close = open_forecast(year, model.dir, model.file_pattern, ensemble, model.dims_map(),
                                   initialization_dates(year, rc.evaluation), sources[0], multi=len(sources) > 1)
        if ds is None:
            return None
        try:
            ds = select_leads(ds, None, steps_needed(rc.evaluation.max_forecast_day, steps))
            if ensemble and rc.evaluation.members:
                ds = select_members(ds, rc.evaluation.members)
            da = ds[model.var]
            if model.units is None:
                da = area_box(ds[[model.var]], rc.area)[model.var]
                keep = implicit_keep(da, rc.area, select)
                values = da.size * (1.0 if keep is None else float(keep.mean()))
            else:
                values = da.size
        finally:
            close()
        return int(values * 4 * _YEAR_FACTOR) + _YEAR_BASE
    except Exception as exc:  # noqa: BLE001 - only a sizing: the run reads the file and reports what is wrong with it
        log.debug(f"forecast year size not estimated: {exc}")
        return None


def select_leads(ds, first=None, last=None, *, strict=False, rain_horizon=None, where="forecast"):
    """Select the lead days ``first`` to ``last`` of a dataset or array with a ``step`` dimension.

    Without ``strict`` this is HCWF's reading: a step 0 is dropped and the steps up to ``last`` kept as they come. With
    ``strict`` (onset_blending's) the days must be whole, distinct and consecutive; they are put in ascending order and
    the step labels become 1..n, the days themselves a ``lead_day`` coordinate. ``rain_horizon`` checks first that the
    file holds the lead days 1..max_day, exactly (``"exact"``) or with later days permitted (``"truncate"``).

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        The data, with a ``step`` dimension.
    first : int, optional
        The first lead day; None starts at the first positive step.
    last : int, optional
        The last lead day; None goes to the last step.
    strict : bool, default False
        Require whole, distinct, consecutive days and renumber the steps 1..n.
    rain_horizon : tuple of (int or None, str), optional
        ``(max_day, policy)``, the lead days the file must hold; None skips the check.
    where : str, default "forecast"
        What the data is, for error messages.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The selected data; with ``strict`` also a ``lead_day`` coordinate over ``step``.

    Raises
    ------
    ValueError
        The filtering removes every day, strict days are not consecutive and distinct, or the rain horizon is not
        met (see `_check_rain_horizon`).
    """
    if not strict and rain_horizon is None:
        if first is None:
            if ds["step"][0].values == 0:
                ds = ds.sel(step=slice(1, None))
        else:
            ds = ds.sel(step=slice(first, None))
        return ds if last is None else ds.sel(step=slice(None, last))
    values = np.asarray(ds["step"].values).reshape(-1)
    numbers = []
    for v in values:
        try:
            numbers.append(int(v))
        except (TypeError, ValueError):
            numbers.append(None)
    if rain_horizon is not None and rain_horizon[0] is not None:
        _check_rain_horizon([v for v, d in zip(values, numbers) if d is not None and (first is None or d >= first)],
                            int(rain_horizon[0]), where, allow_extra=str(rain_horizon[1] or "exact").lower() == "truncate")
    keep = np.array([d is not None and (first is None or d >= first) and (last is None or d <= last) for d in numbers])
    if not keep.any():
        raise ValueError(f"Day filtering removed all columns for: {where}")
    positions = np.flatnonzero(keep)
    days = np.asarray([numbers[p] for p in positions])
    order = np.argsort(days, kind="stable")
    positions, days = positions[order], days[order]
    if len(set(days.tolist())) != len(days) or any(b - a != 1 for a, b in zip(days, days[1:])):
        raise ValueError(f"{where}: lead days must be consecutive and distinct, got {days[:8].tolist()}")
    out = ds.isel(step=positions)
    return out.assign_coords(lead_day=("step", days)).assign_coords(step=np.arange(1, len(days) + 1))


def _whole_day(value) -> int | None:
    """Return a lead day as a whole number, None for anything else.

    Parameters
    ----------
    value : object
        The step label.

    Returns
    -------
    int or None
        The integer value of a finite whole number that is not a boolean, else None.
    """
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return int(numeric) if np.isfinite(numeric) and numeric.is_integer() else None


def _check_rain_horizon(day_values, rain_day_max: int, where: str, *, allow_extra: bool) -> None:
    """Check that a strict rain horizon holds: the lead days 1 to ``rain_day_max`` exactly (later days too, with ``allow_extra``).

    Parameters
    ----------
    day_values : iterable
        The step labels of the file.
    rain_day_max : int
        The last lead day required.
    where : str
        What the data is, for the error message.
    allow_extra : bool
        Accept days after ``rain_day_max``.

    Raises
    ------
    ValueError
        A label is not an integer, a day is duplicated, missing, non-positive or (without ``allow_extra``) extra.
    """
    parsed = [_whole_day(v) for v in day_values]
    invalid = [repr(v) for v, d in zip(day_values, parsed) if d is None]
    valid = [d for d in parsed if d is not None]
    duplicates = sorted({d for d in valid if valid.count(d) > 1})
    actual, required = set(valid), set(range(1, rain_day_max + 1))
    missing, extra = sorted(required - actual), sorted(actual - required)
    problems = []
    if invalid:
        problems.append(f"non-integer day values={invalid[:10]}")
    if duplicates:
        problems.append(f"duplicate days={duplicates[:10]}")
    if missing:
        problems.append(f"missing days={missing[:10]}")
    if [d for d in extra if d < 1]:
        problems.append(f"nonpositive days={[d for d in extra if d < 1][:10]}")
    if [d for d in extra if d > rain_day_max] and not allow_extra:
        problems.append(f"extra days={[d for d in extra if d > rain_day_max][:10]}")
    if problems:
        requirement = (f"days 1..{rain_day_max}, with later days permitted" if allow_extra
                       else f"exactly days 1..{rain_day_max}")
        raise ValueError(f"{where}: strict rainfall horizon requires {requirement}; " + "; ".join(problems))


def select_members(ds, members=None, *, at_most=None, among=None, where="forecast"):
    """Select the members of a dataset or array with a ``member`` dimension.

    ``members`` (HCWF's run setting) names members that must exist. ``at_most`` and ``among`` (onset_blending's) keep the
    members present whose number is at most that and among those; none left is an error.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        The data, with a ``member`` dimension.
    members : sequence, optional
        Members that must exist; when given, only these are selected and the other arguments are ignored.
    at_most : int, optional
        Keep members whose number is at most this.
    among : collection of int, optional
        Keep members whose number is in this.
    where : str, default "forecast"
        What the data is, for the error message.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The selected data; ``ds`` itself when every member is kept.

    Raises
    ------
    ValueError
        No member is left.
    """
    if members:
        return ds.sel(member=list(members))
    numbers = np.asarray(ds["member"].values).astype(int)
    keep = np.ones(len(numbers), dtype=bool)
    if at_most is not None:
        keep &= numbers <= at_most
    if among is not None:
        keep &= np.isin(numbers, among)
    if not keep.any():
        raise ValueError(f"{where}: none of its members are read")
    return ds if keep.all() else ds.isel(member=np.flatnonzero(keep))


_RUN_VALUES = 1 << 23
"""Values (members x units x lead days) of the issues one run of a forecast file holds at most."""


class UnitForecast:
    """One forecast file or zarr store read onto evaluation units, a run of issues at a time (memory stays one run).

    Opens the file lazily as `_load_forecast` does (dimension names, lead days, members), keeps every issue, and puts
    the units of `spec` (those among ``keep_ids``) in id order. `runs` yields ``(first, stop, rain)`` with rain over
    ``(init_time, member, unit, step)`` in the file's dtype for cells and float64 for averaged units.
    When the first lead day kept is d (steps are renumbered 1..n) ``init_time`` is the issue plus d - 1 days, so every
    step has its true date. ``issue_dates`` keeps only the issues on those days, and reads nothing of the others: a file
    that has none of them has no issues and `runs` yields nothing. Use it as a context manager to close the file.

    Parameters
    ----------
    path : str or pathlib.Path
        The NetCDF file, or a zarr store (one source holding the issues of every year).
    model : hcwf.config.model.ModelSpec
        The forecast's settings (variable, dimension names, unit factor).
    spec : hcwf.spatial.units.UnitsSpec
        How the cells turn into units.
    keep_ids : collection of str, optional
        The unit ids to keep; None keeps all.
    issue_dates : iterable of datetime-like or str, optional
        Keep only the issues on these days (dates or ISO texts); None keeps all.
    select : hcwf.config.model.Selection, default NO_SELECTION
        Picks the lead days (``first_lead``, ``last_lead``, ``rain_horizon``), members (``max_member``,
        ``member_ids``) and, for a zarr store, the years of its issues (``model_files_years``, counted as season years
        when ``season`` is set).

    Attributes
    ----------
    path : str or pathlib.Path
        The file or store.
    scale : float
        The factor to millimetres of the file's variable.
    days : numpy.ndarray of int64, shape (step,)
        The lead days kept; their step labels are renumbered 1..n.
    issues : numpy.ndarray of datetime64[ns], shape (init_time,)
        The issue dates kept, normalised to midnight.
    da : xarray.DataArray
        The lazy variable, transposed to ``(init_time, [member], step, *spatial)``.
    n_member : int
        The number of members (1 for a file without a member dimension).
    members : numpy.ndarray, shape (member,)
        The member labels (``[0]`` for a single member).
    spec : hcwf.spatial.units.UnitsSpec
        How the cells turn into units.
    units : hcwf.spatial.units.EvaluationUnits
        The built units.
    positions : numpy.ndarray of int64
        The positions of the kept units among `units`.
    ids : numpy.ndarray of str
        The ids of the kept units, in id order.

    Raises
    ------
    ValueError
        The file has no such variable, or it is not over issue time and lead day (raised on construction, after
        which the file is closed).
    BaseException
        Whatever else failed while reading the file's layout (the file is closed first).
    """

    def __init__(self, path, model, spec: UnitsSpec, *, keep_ids=None, issue_dates=None, select=NO_SELECTION):
        self.path, name = path, Path(path).name
        variable = model.var
        store = is_zarr(path)   # a store holds every year: its issues are all kept (``issue_dates`` picks among them)
        ds, self._close = open_forecast(None, str(path) if store else None, None, None, model.dims_map(), None,
                                        file_path=None if store else str(path))
        try:
            if variable not in ds.variables:
                raise ValueError(f"{name} has no {variable!r} variable (it has: {', '.join(map(str, ds.variables))})")
            da = ds[[variable]][variable]
            if "step" not in da.dims or "init_time" not in da.dims:
                raise ValueError(f"{name}: no {variable!r} variable over issue time, lead day, optional member and "
                                 "spatial dimensions only")
            self.scale = declared_scale(da, model.unit_cvt)
            da = select_leads(da, select.first_lead, select.last_lead, strict=True,
                              rain_horizon=select.rain_horizon, where=f"NetCDF file {name}")
            self.days = np.asarray(da["lead_day"].values)
            self._single = "member" not in da.dims   # one member: its dimension is added to what is read, not to the file
            if not self._single and (select.max_member is not None or select.member_ids is not None):
                da = select_members(da, at_most=select.max_member, among=select.member_ids, where=name)
            self.issues = pd.DatetimeIndex(da["init_time"].values).normalize().to_numpy()
            if store and select.model_files_years:   # the years of a store that are read, as the files of a year are
                years = (pd.DatetimeIndex(self.issues).year.to_numpy() if select.season is None
                         else season_years(self.issues, *select.season))   # a season's year is the year it starts
                keep = np.flatnonzero(np.isin(years, list(select.model_files_years)))
                da, self.issues = da.isel(init_time=keep), self.issues[keep]
            if issue_dates is not None:
                wanted = np.array([np.datetime64(d, "D") for d in issue_dates])
                rows = np.flatnonzero(np.isin(self.issues.astype("datetime64[D]"), wanted))
                da, self.issues = da.isel(init_time=rows), self.issues[rows]
            spatial = [d for d in da.dims if d not in ("init_time", "member", "step")]
            self.da = da.transpose("init_time", *([] if self._single else ["member"]), "step", *spatial)
            self.n_member = 1 if self._single else self.da.sizes["member"]
            self.spec = spec
            self.units, self.positions = select_units(self.da, spec, keep_ids)
            self.ids = self.units.ids[self.positions]
            self.members = np.array([0]) if self._single else np.asarray(self.da["member"].values)
        except BaseException:
            self._close()
            raise

    def __enter__(self):
        """Return the reader itself, for use in a ``with`` block.

        Returns
        -------
        UnitForecast
            This reader.
        """
        return self

    def __exit__(self, *exc):
        """Close the file.

        Parameters
        ----------
        *exc : tuple
            The exception type, value and traceback, if any; ignored.
        """
        self._close()

    def run_bounds(self) -> list[tuple[int, int]]:
        """Return the ``(first, stop)`` issue positions of each run.

        A run is whole storage chunks along ``init_time``, as many as `_RUN_VALUES` values allow.

        Returns
        -------
        list of tuple of (int, int)
            The bounds of the runs, covering every issue in order.
        """
        da = self.da
        per_issue = max(1, self.n_member * len(self.ids) * len(self.days))
        rows = max(1, _RUN_VALUES // per_issue)
        chunks = da.encoding.get("chunksizes") or da.encoding.get("chunks")
        if chunks and len(chunks) == da.ndim:
            stored = int(chunks[da.dims.index("init_time")])
            rows = max(1, -(-rows // stored)) * stored
        n_issue = len(self.issues)
        return [(start, min(n_issue, start + rows)) for start in range(0, n_issue, max(1, min(rows, n_issue)))]

    def run_bytes(self) -> int:
        """Estimate the peak memory to process one run on units: the run and its working copies.

        Returns
        -------
        int
            The estimate in bytes.
        """
        largest = max((stop - start for start, stop in self.run_bounds()), default=0)
        values = largest * self.n_member * len(self.ids) * len(self.days)
        return int(min(values, _RUN_VALUES * 4) * 30) + 512 * 2**20

    def runs(self, bounds=None) -> Iterator[tuple]:
        """Yield ``(first, stop, rain)`` for each run of issues.

        Parameters
        ----------
        bounds : iterable of tuple of (int, int), optional
            The ``(first, stop)`` issue positions of the runs; None uses `run_bounds`.

        Yields
        ------
        tuple of (int, int, xarray.DataArray)
            The positions of the run and its rain over ``(init_time, member, unit, step)``, with ``init_time`` the
            issue plus the first lead day minus one.
        """
        da = self.da
        for start, stop in self.run_bounds() if bounds is None else bounds:
            rain = read_units(da.isel(init_time=slice(start, stop)), self.spec, self.units, self.positions,
                              block_dim="init_time", scale=self.scale)
            if self._single:
                rain = rain.expand_dims(member=[0], axis=1)
            labelled = self.issues[start:stop] + np.timedelta64(int(self.days[0]) - 1, "D")
            yield start, stop, rain.transpose("init_time", "member", "unit", "step").assign_coords(init_time=labelled)
