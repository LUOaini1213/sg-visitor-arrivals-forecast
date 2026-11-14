"""Forecast accuracy and interval metrics. Plain numpy, hand-checked in tests/test_metrics.py."""
from __future__ import annotations

import math

import numpy as np


def _arr(x):
    return np.asarray(x, dtype=float)


def mape(actual, forecast) -> float:
    """Mean absolute percentage error, in percent."""
    a, f = _arr(actual), _arr(forecast)
    return float(np.mean(np.abs(f - a) / np.abs(a)) * 100.0)


def wape(actual, forecast) -> float:
    """Sum of absolute errors over sum of actuals, in percent."""
    a, f = _arr(actual), _arr(forecast)
    return float(np.sum(np.abs(f - a)) / np.sum(np.abs(a)) * 100.0)


def rmse(actual, forecast) -> float:
    a, f = _arr(actual), _arr(forecast)
    return float(np.sqrt(np.mean((f - a) ** 2)))


def seasonal_naive_scale(history, season: int = 12) -> float:
    """Mean absolute seasonal difference of the history (the MASE denominator)."""
    y = _arr(history)
    return float(np.mean(np.abs(y[season:] - y[:-season])))


def mase(actual, forecast, scale: float) -> float:
    a, f = _arr(actual), _arr(forecast)
    return float(np.mean(np.abs(f - a)) / scale)


def coverage(actual, lo, hi) -> float:
    """Share of actuals inside [lo, hi], in percent."""
    a, l, h = _arr(actual), _arr(lo), _arr(hi)
    return float(np.mean((a >= l) & (a <= h)) * 100.0)


def conformal_quantile(abs_residuals, level: float) -> float:
    """Split-conformal radius: the ceil((n+1)*level)-th smallest absolute residual.
    Returns inf when n is too small for the requested level."""
    r = np.sort(_arr(abs_residuals))
    n = len(r)
    k = math.ceil((n + 1) * level)
    if n == 0 or k > n:
        return float("inf")
    return float(r[k - 1])


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index of `current` against `reference`, with bin edges at the
    reference quantiles and the outer bins open-ended. Empty bins are floored at 1e-4."""
    ref, cur = _arr(reference), _arr(current)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1]
    p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=bins) / len(ref)
    q = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=bins) / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))
