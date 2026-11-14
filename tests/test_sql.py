"""The SQL answers in sql/ must equal the pandas answers in sva/segmentation.py."""
import numpy as np
import pandas as pd

from sva import data, segmentation as sg, sql_layer


def _inputs():
    arr = data.load_arrivals()
    markets = [m for m in data.individual_markets() if arr.loc["2019", m].sum() >= sg.MIN_2019_ARRIVALS]
    tv = data.load_visitor_days()
    mv = data.load_market_visitor_days()
    low, _ = sg.low_months(tv)
    return arr, markets, tv, mv, low


def test_sql_recovery_equals_pandas():
    arr, markets, tv, mv, low = _inputs()
    con = sql_layer.build_db(arr, markets, mv, tv, low)
    q = sql_layer.run(con, "recovery_vs_2019").set_index("market").sort_index()
    con.close()
    p = sg.recovery_table(arr, markets).sort_index()
    assert list(q.index) == list(p.index)
    np.testing.assert_allclose(q["recovery_pct"].values, p["recovery_pct"].values, rtol=1e-9)
    np.testing.assert_allclose(q["arrivals_2019"].values, p["arrivals_2019"].values)


def test_sql_low_month_shares_equal_pandas():
    arr, markets, tv, mv, low = _inputs()
    con = sql_layer.build_db(arr, markets, mv, tv, low)
    q = sql_layer.run(con, "low_month_share_2013_2015").set_index("market").sort_index()
    con.close()
    p = sg.measured_low_month_shares(mv, tv, low).sort_index()
    assert list(q.index) == list(p.index)
    for c in ("share_low_pct", "share_other_pct", "over_index"):
        np.testing.assert_allclose(q[c].values, p[c].values, rtol=1e-9)


def test_sql_recovery_hand():
    idx = pd.date_range("2019-01-01", "2020-12-01", freq="MS")
    arr = pd.DataFrame({"A": 10.0, "B": 1.0}, index=idx)
    arr.loc["2020", "A"] = 5.0  # last 12 months = 2020: A at 50%, B at 100%
    tv = pd.Series(1.0, index=idx)
    mv = pd.DataFrame({"A": 1.0}, index=idx[:3])
    con = sql_layer.build_db(arr, ["A", "B"], mv, tv, [1])
    q = sql_layer.run(con, "recovery_vs_2019").set_index("market")
    con.close()
    assert q.loc["A", "recovery_pct"] == 50.0
    assert q.loc["B", "recovery_pct"] == 100.0
