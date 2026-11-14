import numpy as np
import pandas as pd
import pytest

from sva import backtest, config, features, models

H = config.HORIZONS


def _idx(n, start="2010-01-01"):
    return pd.date_range(start, periods=n, freq="MS")


def test_snaive_picks_same_month_last_year():
    logy = np.arange(36, dtype=float)          # value == position; last index 35
    out = models.snaive_log(logy, H)
    # h = 1 -> month 36 - 12 = 24 ; h = 12 -> month 47 - 12 = 35 (the origin month itself)
    assert out[0] == 24 and out[11] == 35
    assert list(out) == list(range(24, 36))


def test_snaive_drift_hand():
    y = np.array([100.0] * 12 + [110.0] * 12)  # every month up 10% on a year earlier
    out = np.expm1(models.snaive_drift_log(y, [1, 12]))
    assert out == pytest.approx([110 * 1.1, 110 * 1.1])


def test_seasonal_index_hand_and_skips_incomplete_or_masked_years():
    idx = _idx(40)                              # 2010-01 .. 2013-04: 3 complete years
    shape = np.tile(np.arange(12, dtype=float), 4)[:40]
    logy = 5.0 + shape
    s, used = models.seasonal_index(logy, idx.month.values, idx.year.values)
    assert used == [2012, 2011, 2010]
    assert s == pytest.approx(np.arange(12) - 5.5)
    logy2 = logy.copy()
    logy2[14] = np.nan                          # a hole in 2011 removes that year
    _, used2 = models.seasonal_index(logy2, idx.month.values, idx.year.values)
    assert used2 == [2012, 2010]
    _, used3 = models.seasonal_index(logy, idx.month.values, idx.year.values, max_years=1)
    assert used3 == [2012]


def test_level_seasonal_exact_on_pure_seasonal_series():
    idx = _idx(40)
    shape = np.sin(2 * np.pi * idx.month.values / 12)
    logy = 10.0 + shape
    out = models.level_seasonal_log(logy, idx.month.values, idx.year.values, H)
    future = pd.date_range(idx[-1] + pd.DateOffset(months=1), periods=12, freq="MS")
    assert out == pytest.approx(10.0 + np.sin(2 * np.pi * future.month.values / 12))


def test_apply_mask_blanks_exactly_the_covid_months(panel):
    m = features.apply_mask(panel, True)
    blank = m.index[m.isna().all(axis=1)]
    assert blank[0] == pd.Timestamp(config.COVID_START + "-01")
    assert blank[-1] == pd.Timestamp(config.COVID_END + "-01")
    assert len(blank) == 26
    assert features.apply_mask(panel, False) is panel


def test_design_target_is_residual_over_baseline(clean_panel):
    Y = clean_panel.iloc[:, :2]
    d = features.build_design(Y)
    T = pd.Timestamp("2018-06-01")
    row = d[(d["series"] == "S1") & (d["origin"] == T) & (d["h"] == 3)].iloc[0]
    hist = Y["S1"].loc[:T]
    base = models.level_seasonal_log(np.log1p(hist.values), hist.index.month.values,
                                     hist.index.year.values, H)[2]
    assert row["base"] == pytest.approx(base)
    assert row["target_month"] == pd.Timestamp("2018-09-01")
    assert row["target"] == pytest.approx(np.log1p(Y["S1"].loc["2018-09-01"]) - base)
    assert row["month_target"] == 9


def test_design_has_no_target_beyond_the_data(clean_panel):
    d = features.build_design(clean_panel.iloc[:, :2])
    last = clean_panel.index[-1]
    assert d.loc[d["target_month"] > last, "target"].isna().all()
    assert d.loc[d["target_month"] <= last, "target"].notna().all()


def test_backtest_naive_rows_match_direct_calls(clean_panel):
    Y = clean_panel.iloc[:, :2]
    T = pd.Timestamp("2019-03-01")
    fc = backtest.run_backtest(Y, None, [T], "asis", backtest.NAIVE_MODELS)
    assert len(fc) == 3 * 2 * 12
    r = fc[(fc["model"] == "snaive") & (fc["series"] == "S0") & (fc["h"] == 1)].iloc[0]
    assert r["target_month"] == pd.Timestamp("2019-04-01")
    assert r["forecast_log"] == pytest.approx(np.log1p(Y["S0"].loc["2018-04-01"]))
    ev = backtest.attach_actuals(fc, Y)
    r = ev[(ev["model"] == "snaive") & (ev["series"] == "S0") & (ev["h"] == 1)].iloc[0]
    assert r["actual"] == Y["S0"].loc["2019-04-01"]
    assert r["forecast"] == pytest.approx(Y["S0"].loc["2018-04-01"])
    assert r["err_log"] == pytest.approx(np.log1p(r["actual"]) - np.log1p(r["forecast"]))


def test_sarima_and_ets_recover_a_seasonal_pattern(clean_panel):
    y = clean_panel["S0"].loc[:"2018-12-01"]
    logy = np.log1p(y.values)
    truth = np.log1p(clean_panel["S0"].loc["2019-01-01":"2019-12-01"].values)
    for fn in (models.sarima_log, models.ets_log):
        mean, se, _ = fn(logy, H)
        assert np.abs(mean - truth).mean() < 0.08      # noise sd is 0.04
        assert (se > 0).all() and se[-1] >= se[0]


def test_sarima_accepts_masked_months(panel):
    y = features.apply_mask(panel, True)["S0"].loc[:"2024-06-01"]
    mean, se, _ = models.sarima_log(np.log1p(y.values), H)
    truth = np.log1p(panel["S0"].loc["2024-07-01":"2025-06-01"].values)
    assert np.isfinite(mean).all()
    assert np.abs(mean - truth).mean() < 0.15
