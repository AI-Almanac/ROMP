"""Exercise the CuPy onset backend's exact rainfall fallback with and without a CUDA device."""

from types import SimpleNamespace

import numpy as np
import pytest

from hcwf.onset import plan as P
from hcwf.onset.backends import gpu
from hcwf.onset.model import Jobs, Status


def _prefix_with_bound(x):
    """Substitute only the CUDA scan, giving each inexact row a conservative test bound."""
    prefix = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
    error = np.where(np.isfinite(prefix).all(axis=1), 1e-10, np.inf)
    return prefix, error


def test_gpu_exact_fallback_on_host(monkeypatch):
    """Check batched GPU selection, masked rain and repeated series on machines without CuPy."""
    monkeypatch.setattr(gpu, "cp", SimpleNamespace(**vars(np), asnumpy=np.asarray))
    monkeypatch.setattr(gpu, "_row_cumsum", _prefix_with_bound)
    monkeypatch.setattr(gpu, "BLOCK_CELLS", 4)
    monkeypatch.setattr(gpu, "_FALLBACK_BATCH", 2)

    trigger = P.CondPlan(P.TOTAL, 0, 3, False, P.Cmp(P.GT, "trigger"))
    veto = P.VetoPlan(P.DRY_WINDOW, 10, P.INSIDE, 3, 13, P.Cmp(P.LT, "dry"))
    plan = P.Plan(P.FIRST_PASSAGE, P.Cmp(P.GE, "wet"), (trigger,), (veto,), False, None, None, False, (),
                  keep_missing=True)
    high = np.finfo(np.float64).max
    rain = np.array([
        [1.2, 16, 0, 1, 16, 3] + [1] * 10,  # False trigger from a prefix difference just over 20.
        [26.8, 1, 1] + [0] * 4 + [5] + [0] * 5 + [1] * 3,  # False veto just below 5.
        [1.2, 16, 0, 1, np.nextafter(17.0, np.inf), 2] + [1] * 10,
        [1.2, 16, 0, 1, 100, 19] + [1] * 10,  # The 100 is masked even during fallback.
        [high, high, 0, 1, 17, 3] + [1] * 10,  # inf - inf for a finite window.
    ])
    missing = np.zeros_like(rain, dtype=bool)
    missing[3, 4] = True
    amounts = {name: np.full(len(rain), mm) for name, mm in [("wet", 1.), ("trigger", 20.), ("dry", 5.)]}
    series = np.array([2, 0, 1, 3, 0, 4])
    starts = np.array([3, 3, 0, 3, 3, 3])
    jobs = Jobs(series, starts, starts, np.full(len(series), rain.shape[1]))
    with np.errstate(over="ignore", invalid="ignore"):
        result = gpu.detect(plan, rain, missing, amounts, jobs)
    expected = np.array([3, -1, 0, -1, -1, 3])
    np.testing.assert_array_equal(result.day, expected)
    np.testing.assert_array_equal(result.status, np.where(expected < 0, Status.NOT_FOUND, Status.ONSET))


@pytest.mark.skipif(not gpu.available(), reason="needs a CUDA device")
def test_gpu_window_error_bounds():
    """Check CUDA row bounds for exact sums, rounded ties, signed inputs and overflow."""
    high = np.finfo(np.float64).max
    rain = np.array([
        [1, 2, 3, 4, 5, 6],
        [1.2, 16, 0, 1, 16, 3],
        [0.1, -1e20, 1, 16, 3, 1e20],
        [high, high, 0, 1, 16, 3],
    ])
    prefix, bounds = gpu._row_cumsum(gpu.cp.asarray(rain))
    prefix, bounds = gpu.cp.asnumpy(prefix), gpu.cp.asnumpy(bounds)
    assert bounds[0] == 0
    assert np.isposinf(bounds[-1])
    for row in (1, 2):
        estimate = prefix[row, 5] - prefix[row, 2] if row == 2 else prefix[row, 6] - prefix[row, 3]
        assert 0 < abs(estimate - 20.0) <= bounds[row] < np.inf
