"""Parse the raw SingStat-style wide CSVs (one row per series, one column per period) into
tidy month-indexed frames. No modelling here."""
from __future__ import annotations

import re

import pandas as pd

from . import config

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
TOTAL_LABEL = "Total International Visitor Arrivals By Place Of Residence"


def parse_period(col: str) -> pd.Timestamp:
    """'2026Sep' -> 2026-09-01 ; '20262Q' -> first month of that quarter (2026-04-01)."""
    m = re.fullmatch(r"(\d{4})([A-Z][a-z]{2})", col)
    if m:
        return pd.Timestamp(int(m.group(1)), _MONTHS[m.group(2)], 1)
    q = re.fullmatch(r"(\d{4})([1-4])Q", col)
    if q:
        return pd.Timestamp(int(q.group(1)), 3 * int(q.group(2)) - 2, 1)
    raise ValueError(f"unrecognised period label: {col!r}")


def wide_to_tidy(raw: pd.DataFrame, name: str = "table") -> pd.DataFrame:
    """Frame indexed by period (ascending), one column per data series. 'na' becomes NaN."""
    labels = raw["DataSeries"].str.strip()
    if labels.duplicated().any():
        raise ValueError(f"{name}: duplicated series labels")
    body = raw.drop(columns="DataSeries").apply(pd.to_numeric, errors="coerce")
    body.index = labels
    out = body.T
    out.index = pd.DatetimeIndex([parse_period(c) for c in out.index], name="month")
    out = out.sort_index()
    if out.index.duplicated().any():
        raise ValueError(f"{name}: duplicated periods")
    out.columns.name = None
    return out


def read_wide(key: str) -> pd.DataFrame:
    return wide_to_tidy(pd.read_csv(config.RAW / f"{key}.csv", dtype=str), key)


def load_arrivals() -> pd.DataFrame:
    """Monthly arrivals by place of residence; columns: 'Total', regions and markets."""
    df = read_wide("arrivals_by_residence").rename(columns={TOTAL_LABEL: "Total"})
    full = pd.date_range(df.index[0], df.index[-1], freq="MS")
    if not df.index.equals(full):
        raise ValueError("arrivals table has missing months")
    return df.astype(float)


def market_hierarchy() -> dict[str, list[str]]:
    """region -> individual markets (excluding the 'Other Markets In ...' residual rows)."""
    raw = pd.read_csv(config.RAW / "arrivals_by_residence.csv", dtype=str)["DataSeries"]
    out: dict[str, list[str]] = {}
    region = None
    for lab in raw:
        indent = len(lab) - len(lab.lstrip())
        name = lab.strip()
        if indent == 4:
            region = name
            out[region] = []
        elif indent == 8 and not name.startswith("Other Markets"):
            out[region].append(name)
    return out


def individual_markets() -> list[str]:
    return [m for ms in market_hierarchy().values() for m in ms]


def forecast_series(arr: pd.DataFrame | None = None) -> list[str]:
    """'Total' plus the top N individual markets by 2019 arrivals (fixed, pre-COVID choice)."""
    arr = load_arrivals() if arr is None else arr
    tot = arr.loc["2019", individual_markets()].sum().sort_values(ascending=False)
    return ["Total"] + list(tot.index[: config.N_MARKETS])


def load_length_of_stay() -> pd.DataFrame:
    return read_wide("arrivals_by_length_of_stay")


def load_visitor_days() -> pd.Series:
    return read_wide("visitor_days")["Visitor Days"].astype(float)


def load_hotel() -> pd.DataFrame:
    return read_wide("hotel_statistics")


def load_fx() -> pd.DataFrame:
    return read_wide("exchange_rates_monthly_avg")


def load_changi() -> pd.DataFrame:
    return read_wide("changi_air_traffic")


def decumulate_ytd(ytd: pd.DataFrame) -> pd.DataFrame:
    """Year-to-date quarterly figures -> single-quarter figures."""
    prev = ytd.groupby(ytd.index.year).shift(1)
    return ytd - prev.fillna(0.0)


def load_receipts_quarterly() -> pd.DataFrame:
    """Tourism receipts (S$ million) per quarter, de-cumulated from the year-to-date table."""
    return decumulate_ytd(read_wide("tourism_receipts_ytd"))


MARKET_RENAMES = {"South Africa (Rep of)": "South Africa (Rep Of)", "UK": "United Kingdom"}


def load_market_visitor_days() -> pd.DataFrame:
    """STB 2013-2015 visitor days by market: month x market (names aligned to arrivals table)."""
    raw = pd.read_csv(config.RAW / "stb_visitor_days_by_market_2013_2015.csv")
    raw["month"] = pd.to_datetime(raw["period"] + "-01")
    raw["cor"] = raw["cor"].str.strip().replace(MARKET_RENAMES)
    out = raw.pivot(index="month", columns="cor", values="vdays").astype(float)
    out.columns.name = None
    return out


def sg_public_holidays() -> pd.DataFrame:
    df = pd.read_csv(config.RAW / "sg_public_holidays.csv", encoding="utf-8",
                     encoding_errors="replace")
    df["date"] = pd.to_datetime(df["date"])
    return df
