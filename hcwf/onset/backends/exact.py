"""Window-local totals for the reference backend, explanations and ambiguous GPU comparisons.

Exact rain is already in binary64 millimetres. Round the sum of those values once, then use the rule's
unmodified comparison. Decimal rounding would change both daily rainfall and finer user thresholds.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def _rounded(total: Fraction) -> float:
    """Round a rational total to binary64, including overflow.

    Parameters
    ----------
    total : fractions.Fraction
        The exact sum of the stored daily values.

    Returns
    -------
    float
        The nearest binary64 total, or signed infinity on overflow.
    """
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _sum(days: np.ndarray) -> float:
    """Sum finite daily values, recovering from overflow of an intermediate partial sum.

    Parameters
    ----------
    days : numpy.ndarray
        One interval with missing days already zeroed.

    Returns
    -------
    float
        The window total in mm.
    """
    try:
        return math.fsum(days)
    except OverflowError:
        return _rounded(sum(map(Fraction.from_float, days), Fraction()))


def window_totals(x: np.ndarray, series, first, last) -> np.ndarray:
    """Sum individual intervals of the original rain, clipping the endpoints to the available days.

    Parameters
    ----------
    x : numpy.ndarray of float64, shape (series, time)
        Daily mm with missing days zeroed.
    series : array_like of int
        Row indices, broadcast with the endpoints.
    first : array_like of int
        First day, inclusive.
    last : array_like of int
        End day, exclusive.

    Returns
    -------
    numpy.ndarray of float64
        Rain totals in the broadcast shape. Empty intervals total zero.
    """
    rows, starts, ends = np.broadcast_arrays(series, np.clip(first, 0, x.shape[1]), np.clip(last, 0, x.shape[1]))
    totals = (_sum(x[s, a:b]) for s, a, b in zip(rows.flat, starts.flat, ends.flat))
    return np.fromiter(totals, dtype=np.float64, count=rows.size).reshape(rows.shape)


def rolling_totals(x: np.ndarray, width: int) -> np.ndarray:
    """Sum each complete fixed-width window without materialising a copy per start day.

    Parameters
    ----------
    x : numpy.ndarray of float64, shape (series, time)
        Daily mm with missing days zeroed.
    width : int
        Number of days in each interval.

    Returns
    -------
    numpy.ndarray of float64, shape (series, max(0, time - width + 1))
        Rain totals by start day.
    """
    count = max(0, x.shape[1] - width + 1)
    if not count:
        return np.empty((len(x), 0), dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)
    totals = (_sum(days) for row in windows for days in row)
    return np.fromiter(totals, dtype=np.float64, count=len(x) * count).reshape(len(x), count)


def growing_totals(x: np.ndarray, series, first, last) -> np.ndarray:
    """Accumulate each search from its origin once, rounding only when recording a total.

    Parameters
    ----------
    x : numpy.ndarray of float64, shape (series, time)
        Daily mm with missing days zeroed.
    series : numpy.ndarray of int, shape (jobs, 1)
        Input row per search.
    first : numpy.ndarray of int, shape (jobs, candidates)
        First day, constant across each search.
    last : numpy.ndarray of int, shape (jobs, candidates)
        Exclusive end days in increasing order.

    Returns
    -------
    numpy.ndarray of float64, shape (jobs, candidates)
        Rain totals since each search origin.
    """
    rows, starts, ends = np.broadcast_arrays(series, first, last)
    out = np.empty(rows.shape, dtype=np.float64)
    if not out.size:
        return out
    for j in range(len(rows)):
        row = x[rows[j, 0]]
        pos = max(0, starts[j, 0])
        total = Fraction()
        for i, end in enumerate(ends[j]):
            while pos < min(end, len(row)):
                total += Fraction.from_float(row[pos])
                pos += 1
            out[j, i] = _rounded(total)
    return out
