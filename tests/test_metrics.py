"""Metric values worked out by hand (the arithmetic is in the comments)."""
import math

import numpy as np
import pytest

from sva import metrics

A = [100.0, 200.0, 400.0]
F = [110.0, 180.0, 400.0]


def test_mape_hand():
    # |10|/100 = 0.10, |20|/200 = 0.10, 0/400 = 0  -> mean 0.0667 -> 6.667 %
    assert metrics.mape(A, F) == pytest.approx(20.0 / 3.0)


def test_wape_hand():
    # (10 + 20 + 0) / 700 = 4.2857 %
    assert metrics.wape(A, F) == pytest.approx(30.0 / 700.0 * 100.0)


def test_rmse_hand():
    # sqrt((100 + 400 + 0) / 3) = 12.9099
    assert metrics.rmse(A, F) == pytest.approx(math.sqrt(500.0 / 3.0))


def test_mase_hand():
    # history with season 2: |3-1|, |5-2|, |4-3|, |9-5| = 2, 3, 1, 4 -> scale 2.5
    hist = [1.0, 2.0, 3.0, 5.0, 4.0, 9.0]
    scale = metrics.seasonal_naive_scale(hist, season=2)
    assert scale == pytest.approx(2.5)
    # MAE = (10 + 20 + 0) / 3 = 10 -> MASE = 4
    assert metrics.mase(A, F, scale) == pytest.approx(4.0)


def test_coverage_hand():
    # inside, on the upper edge (counts), below -> 2 of 3
    assert metrics.coverage([5, 10, 1], [0, 0, 2], [6, 10, 3]) == pytest.approx(200.0 / 3.0)


def test_conformal_quantile_hand():
    r = [0.5, 0.1, 0.3, 0.2, 0.4]          # sorted: .1 .2 .3 .4 .5 ; n = 5
    assert metrics.conformal_quantile(r, 0.5) == 0.3    # ceil(6 * .5) = 3rd smallest
    assert metrics.conformal_quantile(r, 0.8) == 0.5    # ceil(6 * .8) = 5th smallest
    assert metrics.conformal_quantile(r, 0.9) == float("inf")   # ceil(5.4) = 6 > n
    assert metrics.conformal_quantile([], 0.5) == float("inf")


def test_conformal_quantile_gives_nominal_coverage():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        e = np.abs(rng.normal(size=41))
        hits.append(e[-1] <= metrics.conformal_quantile(e[:-1], 0.8))
    assert 0.74 < np.mean(hits) < 0.88


def test_psi_hand():
    # reference 1..10 with 2 bins -> edge at the median 5.5; reference is 50/50.
    # current has 2 of 10 below the edge: p = (.5, .5), q = (.2, .8)
    ref = list(range(1, 11))
    cur = [1, 2, 6, 7, 8, 9, 10, 10, 10, 10]
    expect = (0.2 - 0.5) * math.log(0.2 / 0.5) + (0.8 - 0.5) * math.log(0.8 / 0.5)
    assert metrics.psi(ref, cur, bins=2) == pytest.approx(expect)
    assert metrics.psi(ref, ref, bins=2) == pytest.approx(0.0)
