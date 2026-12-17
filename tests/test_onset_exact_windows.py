"""Exact-mode rainfall decisions must depend only on the stored days in the requested interval."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from hcwf.onset import model as m
from hcwf.onset import plan as P
from hcwf.onset.backends import gpu, numba_cpu, reference
from test_onset_reference import definition, fixed, named, passage, total


@pytest.fixture(params=[reference, numba_cpu, gpu], ids=["reference", "numba", "gpu"])
def backend(request):
    """Exercise each available backend on identical inputs."""
    module = request.param
    if module != reference and not module.available():
        pytest.skip(f"{module.__name__} unavailable")
    return module


def _detect(backend, rule, rain, start, *, end=None, thresholds=None, windows=None, missing=None, policy="flag"):
    """Run an exact search for each row, restricted to a single candidate by default."""
    plan = P.compile(definition(rule), missing=policy)
    rain = np.asarray(rain, dtype=np.float64)
    n, width = rain.shape
    amounts, invalid = P.resolve_amounts(plan, thresholds or {}, n_series=n, exact=True)
    assert not invalid.any()
    jobs = m.Jobs(np.arange(n), np.full(n, start), np.full(n, start if end is None else end), np.full(n, width))
    mask = np.zeros_like(rain, dtype=bool) if missing is None else missing
    return backend.detect(plan, rain, mask, amounts, jobs, amount_windows=windows)


def _expect(result, days):
    """Check both the first date and whether the rule fired."""
    np.testing.assert_array_equal(result.day, days)
    np.testing.assert_array_equal(result.status, np.where(np.asarray(days) < 0, m.Status.NOT_FOUND, m.Status.ONSET))


def test_rain_before_the_window_cannot_change_a_strict_tie(backend):
    """Preserve a real one-step exceedance even when a false tie produces the same prefix difference."""
    rain = [[0, 0, 0, 1, 16, 3], [1.2, 16, 0, 1, 16, 3],
            [1.2, 16, 0, 1, np.nextafter(17., np.inf), 2],
            [1.2, 16, 0, 1, np.nextafter(17., -np.inf), 2]]
    for op, expected in [("gt", [-1, -1, 3, -1]), ("ge", [3, 3, 3, -1])]:
        _expect(_detect(backend, passage([total(1, 3, fixed(op, 200))]), rain, 3), expected)


@pytest.mark.parametrize("op,compare", [("lt", np.less), ("le", np.less_equal),
                                        ("gt", np.greater), ("ge", np.greater_equal)])
def test_round_once_before_each_comparison(backend, op, compare):
    """Compare the stored floats against a rational oracle at the tie and both adjacent thresholds."""
    rng = np.random.default_rng(451)
    days = rng.normal(1.0, 5.0, size=(64, 10))
    days[0] = 0.1
    days[1] = [9.3, 9, 4.4] + [0] * 7
    days[2:8, :3] = list(permutations([20., 2.**-49, 2.**-103]))
    days[2:8, 3:] = 0
    days[8] = [1.e20, 1., -1.e20] + [0] * 7
    days[9] = [np.nextafter(0., 1.)] * 10
    rounded = np.array([float(sum(map(Fraction.from_float, row))) for row in days])
    limits = np.concatenate([rounded, np.nextafter(rounded, -np.inf), np.nextafter(rounded, np.inf)])
    rain = np.tile(np.column_stack([rng.uniform(0, 10, (len(days), 45)), days]), (3, 1))
    plan = passage([total(1, 10, named(op, "rain"))])
    got = _detect(backend, plan, rain, 45, thresholds={"rain": limits})
    _expect(got, np.where(compare(np.tile(rounded, 3), limits), 45, -1))


def test_dry_window_veto_keeps_comparison_strictness(backend):
    """Require the 5 mm tie and its neighbours to behave identically for the same ten days."""
    rain = [[24.8, 1, 1, 1, 1] + [0] * 4 + [value] + [0] * 5
            for value in [5., np.nextafter(5., -np.inf), np.nextafter(5., np.inf)]]
    for op, expected in [("lt", [0, -1, 0]), ("le", [-1, -1, 0])]:
        veto = m.Veto(m.DryWindow(10, fixed(op, 50)), m.Span(6, 15), "inside")
        rule = passage([total(1, 5, fixed("gt", 200))], [veto])
        _expect(_detect(backend, rule, rain, 0), expected)


def test_growing_total_retains_origin_when_threshold_changes(backend):
    """A change of forecast threshold must not reset the start of an accumulation."""
    rule = passage([total(1, 1, named("gt", "rain"), since=True)])
    got = _detect(backend, rule, [[1.2, 16, 0, 1, 16, 3, 2]], 3, end=6,
                  thresholds={"rain": np.array([[30., 20.]])}, windows=[1, 6])
    _expect(got, [6])


def test_missing_days_obey_the_policy_during_refinement(backend):
    """A flagged gap stays unknown and an ignored gap contributes zero even with a nonzero placeholder."""
    rule = passage([total(1, 3, fixed("gt", 200))])
    rain = [[1.2, 16, 0, 1, 100, 19]]
    missing = np.array([[False, False, False, False, True, False]])
    _expect(_detect(backend, rule, rain, 3, missing=missing, policy="keep"), [-1])
    got = _detect(backend, rule, rain, 3, missing=missing)
    assert got.status.tolist() == [m.Status.INSUFFICIENT_DATA]


def test_finite_windows_survive_overflow_in_other_days(backend):
    """Overflow in a prefix or an intermediate partial sum cannot turn a later comparison into NaN."""
    high = np.finfo(float).max
    rule = passage([total(1, 4, fixed("gt", 200))])
    rain = [[high, high, 1, 16, 3, 0], [high, high, 1, 16, 3, 1], [0, 0, high, high, -high, -high]]
    with np.errstate(over="ignore", invalid="ignore"):
        _expect(_detect(backend, rule, rain, 2), [-1, 2, -1])


def test_growing_span_before_its_origin_has_no_rain(backend):
    """An end before the job origin denotes an empty interval, including for inexact prefixes."""
    rule = passage([total(1, -1, fixed("ge", 0), since=True)])
    got = _detect(backend, rule, [[1., 1., 3., 4., 4.], [1.2, 16., 3., 4., 4.]], 2, end=4)
    _expect(got, [2, 2])


@pytest.mark.parametrize("width", [1, 3, 10, 180])
def test_rolling_totals_remove_days_without_leaving_roundoff(width):
    """Check every climate window against independent rounding, including signed cancellation."""
    rng = np.random.default_rng(521)
    x = np.round(rng.normal(size=(4, 200)), 1)
    x[1, ::8] = 1.e20
    x[1, 3::8] = -1.e20
    x[2] = np.ldexp(x[2], rng.integers(-900, 900, 200))
    x[3] = 0
    x[3, :4] = [1.2, 20., 2.**-49, 2.**-103]
    windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)
    wanted = [[float(sum(map(Fraction.from_float, days))) for days in row] for row in windows]
    np.testing.assert_array_equal(numba_cpu.rolling_totals(x, width), wanted)


def test_rolling_overflow_is_contained_in_the_affected_window():
    """Even a truly overflowing interval must leave a future finite window intact."""
    high = np.finfo(float).max
    x = np.array([[high, high, -high, 1., 2.]])
    np.testing.assert_array_equal(numba_cpu.rolling_totals(x, 2), [[np.inf, 0., -high, 3.]])
