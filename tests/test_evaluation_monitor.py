import numpy as np
import pandas as pd
import pytest

from sva import config, evaluation as E, monitor


def _ev(rows):
    df = pd.DataFrame(rows, columns=["strategy", "model", "series", "origin", "h", "forecast", "actual"])
    df["origin"] = pd.to_datetime(df["origin"])
    df["target_month"] = [o + pd.DateOffset(months=int(h)) for o, h in zip(df["origin"], df["h"])]
    df["forecast_log"] = np.log1p(df["forecast"])
    df["err_log"] = np.log1p(df["actual"]) - df["forecast_log"]
    df["se_log"] = np.nan
    return df


def test_accuracy_table_hand():
    ev = _ev([
        ["asis", "m", "Total", "2015-01-01", 1, 110, 100],   # APE 10 %, abs err 10
        ["asis", "m", "Total", "2015-02-01", 1, 180, 200],   # APE 10 %, abs err 20
        ["asis", "m", "A", "2015-01-01", 1, 50, 40],         # APE 25 %, abs err 10
        ["asis", "m", "A", "2015-02-01", 1, 30, 40],         # APE 25 %, abs err 10
        ["asis", "m", "B", "2015-01-01", 1, 10, 10],         # 0
        ["asis", "m", "B", "2015-02-01", 1, 9, 10],          # APE 10 %, abs err 1
    ])
    acc = E.accuracy_table(ev, pd.Series({"Total": 10.0, "A": 5.0, "B": 1.0})).iloc[0]
    assert acc["mape_total"] == pytest.approx(10.0)
    assert acc["mape_markets"] == pytest.approx((25.0 + 5.0) / 2)        # mean of market MAPEs
    assert acc["mase_all"] == pytest.approx((15 / 10 + 10 / 5 + 0.5 / 1) / 3)
    assert acc["n_origins"] == 2


def test_windows_exclude_forecasts_into_and_out_of_covid():
    ev = _ev([
        ["asis", "m", "Total", "2014-11-01", 1, 1, 1],    # before the pre window
        ["asis", "m", "Total", "2019-06-01", 6, 1, 1],    # target 2019-12: pre
        ["asis", "m", "Total", "2019-06-01", 12, 1, 1],   # target 2020-06: into COVID
        ["asis", "m", "Total", "2021-01-01", 3, 1, 1],    # inside COVID
        ["asis", "m", "Total", "2023-02-01", 1, 1, 1],    # one month before the post window
        ["asis", "m", "Total", "2023-03-01", 1, 1, 1],    # post
    ])
    assert E.window_mask(ev, "pre").tolist() == [False, True, False, False, False, False]
    assert E.window_mask(ev, "post").tolist() == [False, False, False, False, False, True]
    with pytest.raises(ValueError):
        E.window_mask(ev, "other")


def test_combined_mask_policy_has_no_covid_era_residuals():
    ev = _ev([
        ["asis", "m", "Total", "2019-06-01", 6, 1, 1],
        ["asis", "m", "Total", "2019-06-01", 12, 1, 1],
        ["asis", "m", "Total", "2021-01-01", 3, 1, 1],
        ["asis", "m", "Total", "2023-06-01", 1, 1, 1],
        ["mask", "m", "Total", "2023-06-01", 1, 1, 1],
    ])
    out = E.combined_strategy(ev, "mask")
    assert sorted(out["origin"].dt.strftime("%Y-%m")) == ["2019-06", "2023-06"]
    assert out[out["origin"] == "2023-06-01"]["strategy"].tolist() == ["mask"]
    assert len(E.combined_strategy(ev, "asis")) == 4


def test_win_rate_and_bootstrap_sign():
    rows = []
    for i, o in enumerate(pd.date_range("2015-01-01", periods=30, freq="MS")):
        rows.append(["asis", "snaive", "Total", o, 1, 120, 100])
        rows.append(["asis", "good", "Total", o, 1, 105 if i % 5 else 130, 100])   # better 4 times in 5
    ev = _ev(rows)
    assert E.win_rate(ev, "good") == pytest.approx(80.0)
    bs = E.paired_block_bootstrap(ev, "good", "snaive", block=6, n_boot=300)
    # mean APE: good = (24 * 5 + 6 * 30) / 30 = 10, snaive = 20
    assert bs["mean_diff_pp"] == pytest.approx(-10.0)
    assert bs["ci95_hi"] < 0 and bs["n_origins"] == 30


def test_conformal_intervals_cover_at_nominal_rate_on_stationary_errors():
    rng = np.random.default_rng(1)
    origins = pd.date_range("2000-01-01", periods=300, freq="MS")
    parts = []
    for s in range(20):
        parts.append(pd.DataFrame({"model": "m", "series": f"s{s}", "h": 1, "origin": origins,
                                   "target_month": origins + pd.DateOffset(months=1),
                                   "err_log": rng.normal(0, 0.1, 300), "se_log": 0.1}))
    evc = E.add_conformal(pd.concat(parts, ignore_index=True))
    cov = E.coverage_table(evc).set_index(["scheme", "level"])["coverage"]
    assert abs(cov[("exp", 80)] - 80) < 2 and abs(cov[("exp", 95)] - 95) < 1.5
    assert abs(cov[("roll", 80)] - 80) < 3
    assert abs(cov[("native", 80)] - 80) < 2      # se equals the true sd here
    # a shift in error size after the calibration period shows up as under-coverage
    late = evc["origin"] >= "2020-01-01"
    evc2 = evc.copy()
    evc2.loc[late, "err_log"] *= 3
    cov2 = E.coverage_table(evc2[late]).set_index(["scheme", "level"])["coverage"]
    assert cov2[("exp", 80)] < 50


# ---------------------------------------------------------------------------- monitor
def _metric(values, start="2013-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"))


def test_performance_threshold_hand():
    m = _metric([1.0, 2.0, 3.0, 4.0, 5.0])
    # rolling-3 means: 2, 3, 4 -> mean 3, sd 1 -> threshold 3 + 3 * 1
    assert monitor.performance_threshold(m) == pytest.approx(6.0)


def test_performance_monitor_quiet_then_alarm():
    rng = np.random.default_rng(2)
    quiet = list(0.05 + rng.normal(0, 0.005, 60).clip(-0.01, 0.01))
    m = _metric(quiet + [0.9, 0.9, 0.9] + quiet[:6])
    ref_end = m.index[23]
    out = monitor.performance_monitor(m, ref_end)
    assert not out["alarm"].iloc[:60].any()
    assert out["alarm"].iloc[60]                      # fires on the first bad month
    assert not out["alarm"].iloc[66:].any()           # clears once the window is clean again
    assert not out.loc[:ref_end, "alarm"].any()
    s = monitor.alarm_summary(out.loc[m.index[24]:, "alarm"], m.index[60])
    assert s["alarms_before_break"] == 0 and s["months_checked_before_break"] == 36
    assert s["first_alarm_from_break"] == m.index[60].strftime("%Y-%m")
    assert s["alarm_months_from_break"] == 5          # 3 bad months + 2 while they leave the window


def _design(n_months=60, n_series=16, shift_at=None, seed=0):
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2012-01-01", periods=n_months, freq="MS")
    rows = []
    for i, o in enumerate(origins):
        for s in range(n_series):
            v = rng.normal(0, 0.1, 4)
            if shift_at is not None and i >= shift_at:
                v[2] -= 2.0
            rows.append(dict(origin=o, series=f"s{s}", dev0=v[0], trend3=v[1], trend12=v[2], fx_yoy=v[3]))
    return pd.DataFrame(rows), origins


def test_data_drift_rule_quiet_on_stationary_inputs_and_fires_on_shift():
    d, origins = _design()
    quiet = monitor.data_drift_monitor(d, origins[40])
    assert not quiet["alarm"].any()
    assert quiet["tail_max"].max() <= monitor.TAIL_ALARM
    d2, _ = _design(shift_at=50)
    out = monitor.data_drift_monitor(d2, origins[40])
    assert not out["alarm"].iloc[:9].any()
    assert out.loc[origins[50], "alarm"] and out.loc[origins[50], "tail_trend12"] == 100.0
    assert out.loc[origins[50], "tail_dev0"] <= monitor.TAIL_ALARM


def test_tail_share_reference_is_strictly_before_the_scored_month():
    d, origins = _design(shift_at=50)
    T = origins[50]
    a = monitor.tail_share_row(d, T)
    d2 = d.copy()
    d2.loc[d2["origin"] > T, ["dev0", "trend3", "trend12", "fx_yoy"]] = 1e6
    assert monitor.tail_share_row(d2, T) == a
    # the scored month itself is not part of its own reference band
    assert a["tail_trend12"] == 100.0
