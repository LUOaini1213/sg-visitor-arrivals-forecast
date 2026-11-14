"""The tidy tables in SQLite (standard library) and the analyst queries in sql/.
tests/test_sql.py checks that the SQL answers equal the pandas answers."""
from __future__ import annotations

import sqlite3

import pandas as pd

from . import config, segmentation

SQL_DIR = config.ROOT / "sql"


def _long(df: pd.DataFrame, value: str) -> pd.DataFrame:
    out = df.stack().rename(value).rename_axis(["month", "market"]).reset_index()
    out["month"] = out["month"].dt.strftime("%Y-%m")
    return out


def build_db(arr: pd.DataFrame, markets: list[str], market_vd: pd.DataFrame,
             total_vd: pd.Series, low: list[int]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    _long(arr[markets], "arrivals").to_sql("arrivals", con, index=False)
    mv = market_vd.drop(columns=[c for c in segmentation.STB_AGGREGATES if c in market_vd.columns])
    _long(mv, "vdays").to_sql("market_visitor_days", con, index=False)
    tv = total_vd.rename("vdays").rename_axis("month").reset_index()
    tv["month"] = tv["month"].dt.strftime("%Y-%m")
    tv.to_sql("total_visitor_days", con, index=False)
    pd.DataFrame({"m": low}).to_sql("low_months", con, index=False)
    return con


def run(con: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query((SQL_DIR / f"{name}.sql").read_text(encoding="utf-8"), con)
