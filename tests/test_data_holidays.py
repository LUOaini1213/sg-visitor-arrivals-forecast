import hashlib
import json

import pandas as pd
import pytest

from sva import config, data, holidays


def test_parse_period():
    assert data.parse_period("2026Sep") == pd.Timestamp("2026-09-01")
    assert data.parse_period("2008Jan") == pd.Timestamp("2008-01-01")
    assert data.parse_period("20262Q") == pd.Timestamp("2026-04-01")
    with pytest.raises(ValueError):
        data.parse_period("2026-09")


def test_wide_to_tidy_orders_months_and_reads_na():
    raw = pd.DataFrame({"DataSeries": ["Total", "    A"], "2020Feb": ["5", "na"], "2020Jan": ["3", "1"]})
    out = data.wide_to_tidy(raw)
    assert list(out.index) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")]
    assert out["Total"].tolist() == [3, 5]
    assert out["A"].iloc[0] == 1 and pd.isna(out["A"].iloc[1])


def test_wide_to_tidy_rejects_duplicate_labels():
    raw = pd.DataFrame({"DataSeries": ["A", "  A"], "2020Jan": ["1", "2"]})
    with pytest.raises(ValueError):
        data.wide_to_tidy(raw)


def test_decumulate_ytd_hand():
    idx = pd.to_datetime(["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01", "2020-01-01", "2020-04-01"])
    ytd = pd.DataFrame({"r": [10.0, 25.0, 45.0, 70.0, 8.0, 9.0]}, index=idx)
    assert data.decumulate_ytd(ytd)["r"].tolist() == [10.0, 15.0, 20.0, 25.0, 8.0, 1.0]


def test_committed_snapshot_matches_provenance():
    prov = json.loads((config.RAW / "provenance.json").read_text())["files"]
    assert {p["key"] for p in prov} == set(config.DATASETS)
    for p in prov:
        raw = (config.RAW / p["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == p["sha256"], p["file"]
        assert len(raw) == p["bytes"]
        assert p["licence"] == "Singapore Open Data Licence v1.0"
        assert p["page_url"].startswith("https://data.gov.sg/datasets/")


def test_arrivals_table_shape_and_hierarchy():
    arr = data.load_arrivals()
    assert arr.index[0] == pd.Timestamp("2008-01-01")
    assert not arr.isna().any().any()
    h = data.market_hierarchy()
    # regions add up to the total, and markets + the residual row add up to their region
    regions = list(h) + ["Others"] if "Others" not in h else list(h)
    assert (arr[regions].sum(axis=1) - arr["Total"]).abs().max() == 0
    sea = h["Southeast Asia"] + ["Other Markets In Southeast Asia"]
    assert (arr[sea].sum(axis=1) - arr["Southeast Asia"]).abs().max() == 0
    assert data.forecast_series(arr)[0] == "Total"
    assert len(data.forecast_series(arr)) == config.N_MARKETS + 1


def test_market_visitor_days_names_align():
    mv = data.load_market_visitor_days()
    arr = data.load_arrivals()
    assert set(mv.columns) - set(arr.columns) == {"ASEAN", "Scandinavia"}
    assert len(mv) == 36


# ---------------------------------------------------------------------------- holidays
def test_window_split_across_months_hand():
    idx = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    s = holidays.month_shares(idx)
    # Chinese New Year 29 Jan 2025, 7-day window 29 Jan..4 Feb: 3 days in Jan, 4 in Feb
    assert s.loc["2025-01-01", "cny"] == pytest.approx(3 / 7)
    assert s.loc["2025-02-01", "cny"] == pytest.approx(4 / 7)
    # Eid 31 Mar 2025, window 29 Mar..7 Apr: 3 days in Mar, 7 in Apr
    assert s.loc["2025-03-01", "eid"] == pytest.approx(0.3)
    assert s.loc["2025-04-01", "eid"] == pytest.approx(0.7)


def test_each_festival_window_sums_to_one_per_year():
    idx = pd.date_range("2008-01-01", "2027-12-01", freq="MS")
    s = holidays.month_shares(idx)
    yearly = s.groupby(s.index.year).sum()
    assert (yearly[["cny", "diwali", "easter"]] - 1).abs().max().max() < 1e-9
    # Eid moves about 11 days earlier each year, so a calendar year holds one window (rarely parts of two)
    assert yearly["eid"].between(0.99, 1.01).all()


def test_holiday_table_agrees_with_mom_2020_2027():
    mom = data.sg_public_holidays()
    mom = mom[~mom["holiday"].str.contains("Observed")]
    fest = holidays.festival_dates()
    checks = {"cny": "Chinese New Year", "eid": "Hari Raya Puasa", "diwali": "Deepavali"}
    n = 0
    for key, label in checks.items():
        first = mom[mom["holiday"] == label].groupby(mom["date"].dt.year)["date"].min()
        mine = {d.year: d for d in fest[key]}
        for year, d in first.items():
            assert abs((pd.Timestamp(mine[year]) - d).days) <= 1, (key, year)
            n += 1
    assert n == 24   # 3 festivals x 8 years


def test_month_shares_refuses_uncovered_years():
    with pytest.raises(ValueError):
        holidays.month_shares(pd.date_range("2028-01-01", "2029-01-01", freq="MS"))
