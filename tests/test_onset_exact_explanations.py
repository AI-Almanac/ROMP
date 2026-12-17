"""Check rainfall values behind exact-mode explanations and climatological thresholds."""

import numpy as np
import pytest
import xarray as xr

from hcwf.onset import model as m
from hcwf.onset.climatology import compute_threshold
from hcwf.onset.explain import trace_observed
from hcwf.onset.ingest import ingest
from test_onset_engine import definition, season


def _rain(values):
    """Ingest a single January series in millimetres."""
    dates = np.datetime64("2000-01-01") + np.arange(len(values))
    series = xr.DataArray(values, dims="time", coords={"time": dates})
    return ingest(series, units="mm", day_boundary="00 UTC, labelled by start", rain_resolution="exact")


@pytest.mark.parametrize("since_start", [False, True])
def test_explain_trigger_ignores_rain_before_the_search(since_start):
    """A strict tie fails, whether the first window slides or grows from the season's start."""
    rain = _rain([1.2, 16, 0, 1, 16, 3, 2])
    total = m.Total(m.Span(1, 3, since_search_start=since_start), m.Comparison("gt", m.Amount(tenths=200)))
    rule = definition(m.FirstPassage((total,)), (season("jan", (1, 4), (1, 7)),))
    trace = trace_observed(rule, rain, year=2000, lat=None, lon=None)
    assert trace.result.day == 4
    assert [(c.state, c.checks[0].value) for c in trace.candidates] == [
        ("F", 20.0), ("T", 22.0 if since_start else 21.0)
    ]


@pytest.mark.parametrize("op", ["lt", "le"])
def test_explain_dry_window_obeys_the_comparison_on_a_tie(op):
    """The same 5 mm window passes a strict veto and is reported at exactly 5 mm for an inclusive one."""
    rain = _rain([24.8, 1, 1, 1, 1] + [0] * 4 + [5] + [0] * 5)
    trigger = m.Total(m.Span(1, 5), m.Comparison("gt", m.Amount(tenths=200)))
    dry = m.DryWindow(10, m.Comparison(op, m.Amount(tenths=50)))
    veto = m.Veto(dry, m.Span(6, 15), "inside")
    rule = definition(m.FirstPassage((trigger,), (veto,)), (season("jan", (1, 1), (1, 15)),))
    trace = trace_observed(rule, rain, year=2000, lat=None, lon=None)
    check = trace.candidates[0].checks[1]
    if op == "lt":
        assert check.outcome == "pass" and check.spell is None
        assert trace.result.day == 0
    else:
        assert check.outcome == "fail" and check.spell.total_mm == 5.0


def test_explain_extended_dry_run_sums_the_whole_spell():
    """Dry-run counts and the displayed rainfall total use the same extended interval."""
    rain = _rain([24.8] + [0.1] * 10)
    trigger = m.WetDays(m.Span(1, 1), "ge", 1)
    veto = m.Veto(m.DryRun(3), m.Span(2, 11), "inside")
    rule = definition(m.FirstPassage((trigger,), (veto,)), (season("jan", (1, 1), (1, 11)),))
    trace = trace_observed(rule, rain, year=2000, lat=None, lon=None)
    spell = trace.candidates[0].checks[1].spell
    assert (spell.first, spell.last, spell.total_mm) == (1, 10, 1.0)


def test_exact_quantile_uses_only_complete_windows_and_rounds_each_total_once():
    """The maximum excludes windows with a gap, and earlier days do not perturb the exact 20 mm tie."""
    rain = _rain([1.2, 16, 0, 1, 16, 3, np.nan, 100, 100])
    spec = m.ThresholdSpec("quantile_total", days=3, quantile=1.0)
    assert compute_threshold(spec, rain, (2000, 2000), max_missing_fraction=0.2) == 20.0
    assert np.isnan(compute_threshold(spec, rain, (2000, 2000)))


def test_exact_quantile_retains_the_last_bit_of_a_fine_amount():
    """An amount past a rounding midpoint survives in a one-window quantile."""
    rain = _rain([20, 2.0 ** -49, 2.0 ** -103])
    spec = m.ThresholdSpec("quantile_total", days=3, quantile=0.5)
    assert compute_threshold(spec, rain, (2000, 2000)) == np.nextafter(20.0, np.inf)
