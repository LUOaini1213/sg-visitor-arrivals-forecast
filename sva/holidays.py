"""Source-market holiday calendar features.

Festival dates are known years ahead, so using the holiday position of a *future* target month
is not leakage. Dates for Chinese New Year, Eid al-Fitr and Diwali are hand-entered (main day,
+/- 1 day between countries); the 2020-2027 entries are cross-checked against the MOM public
holiday table in tests/test_data_holidays.py. Easter is computed (dateutil).

Feature = share of a festival's travel window that falls in a given month, e.g. a 7-day
Chinese New Year window starting 29 Jan puts 3/7 in January and 4/7 in February.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
from dateutil.easter import easter

CNY = ["2007-02-18", "2008-02-07", "2009-01-26", "2010-02-14", "2011-02-03", "2012-01-23",
       "2013-02-10", "2014-01-31", "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16",
       "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10",
       "2025-01-29", "2026-02-17", "2027-02-06", "2028-01-26"]
EID = ["2007-10-13", "2008-10-01", "2009-09-20", "2010-09-10", "2011-08-30", "2012-08-19",
       "2013-08-08", "2014-07-28", "2015-07-17", "2016-07-06", "2017-06-25", "2018-06-15",
       "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02", "2023-04-22", "2024-04-10",
       "2025-03-31", "2026-03-20", "2027-03-10", "2028-02-27"]
DIWALI = ["2007-11-09", "2008-10-28", "2009-10-17", "2010-11-05", "2011-10-26", "2012-11-13",
          "2013-11-03", "2014-10-23", "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07",
          "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31",
          "2025-10-20", "2026-11-08", "2027-10-29", "2028-10-17"]

# (first offset, last offset) in days relative to the festival's main day
WINDOWS = {"cny": (0, 6), "eid": (-2, 7), "diwali": (-2, 4), "easter": (-3, 7)}
FIRST_YEAR, LAST_YEAR = 2007, 2028


def festival_dates() -> dict[str, list[dt.date]]:
    out = {k: [dt.date.fromisoformat(d) for d in v]
           for k, v in (("cny", CNY), ("eid", EID), ("diwali", DIWALI))}
    out["easter"] = [easter(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)]
    return out


def month_shares(index: pd.DatetimeIndex) -> pd.DataFrame:
    """For each month in index: share of each festival window falling in that month (0..1)."""
    if index.min().year < FIRST_YEAR or index.max().year > LAST_YEAR - 1:
        raise ValueError("holiday table does not cover the requested months")
    out = pd.DataFrame(0.0, index=index, columns=list(WINDOWS))
    for name, dates in festival_dates().items():
        lo, hi = WINDOWS[name]
        n = hi - lo + 1
        for d in dates:
            for off in range(lo, hi + 1):
                day = d + dt.timedelta(days=off)
                m = pd.Timestamp(day.year, day.month, 1)
                if m in out.index:
                    out.at[m, name] += 1.0 / n
    return out
