"""Feature table for the global LightGBM model.

One row per (series, origin month t, horizon h). Every feature of a row is computed from data
dated <= t, except calendar features of the target month (festival dates are known in advance).
The target is the log residual of the actual at t+h over the level_seasonal baseline made at t.

Because a row depends only on history up to its own origin, the table is built once and the
backtest selects training rows with t+h <= T for a forecast origin T (sva/backtest.py).
tests/test_leakage.py perturbs the future and checks that rows and forecasts do not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, holidays
from .models import seasonal_index

H = config.HORIZONS
FESTIVALS = list(holidays.WINDOWS)

LAG_FEATURES = ["series_code", "h", "month_target", "dev0", "dev1", "trend3", "trend12",
                "seas_target"]
HOLIDAY_FEATURES = [f"{f}_target" for f in FESTIVALS] + [f"{f}_origin" for f in FESTIVALS]
COVARIATE_FEATURES = ["fx_yoy", "fx_3m", "air_yoy", "pax_yoy"]
FEATURE_SETS = {
    "lgbm_lags": LAG_FEATURES,
    "lgbm_hol": LAG_FEATURES + HOLIDAY_FEATURES,
    "lgbm_full": LAG_FEATURES + HOLIDAY_FEATURES + COVARIATE_FEATURES,
}
MIN_HISTORY = 15  # months of history needed before the first origin (trend12 window)


def apply_mask(Y: pd.DataFrame, mask: bool) -> pd.DataFrame:
    """COVID handling 'mask': the months COVID_START..COVID_END become missing."""
    if not mask:
        return Y
    out = Y.copy()
    out.loc[config.COVID_START:config.COVID_END] = np.nan
    return out


def _yoy3(x: pd.Series) -> pd.Series:
    r = x.rolling(3).sum()
    return np.log(r) - np.log(r.shift(12))


def covariate_frame(index: pd.DatetimeIndex, series: list[str], fx: pd.DataFrame,
                    changi: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Origin-dated public covariates (all backward-looking): exchange-rate changes for the
    market's currency and Changi aircraft-arrival / passenger-arrival growth."""
    fx = fx.reindex(index)
    out = {"fx_yoy": pd.DataFrame(np.nan, index=index, columns=series),
           "fx_3m": pd.DataFrame(np.nan, index=index, columns=series)}
    for s in series:
        cur = config.FX_OF_MARKET.get(s)
        if cur is not None and cur in fx.columns:
            lf = np.log(fx[cur])
            out["fx_yoy"][s] = lf - lf.shift(12)
            out["fx_3m"][s] = lf - lf.shift(3)
    ch = changi.reindex(index)
    air = _yoy3(ch["Aircraft Arrivals"])
    pax = _yoy3(ch["Passengers Arriving"])
    out["air_yoy"] = pd.DataFrame({s: air for s in series})
    out["pax_yoy"] = pd.DataFrame({s: pax for s in series})
    return out


def build_design(Y: pd.DataFrame, covars: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Y: months x series (arrivals, NaN = masked). Returns the row table described above, with
    columns: series, origin, h, target_month, base (level_seasonal log forecast), target, and
    all features. `target` is NaN where t+h is beyond the data or masked."""
    idx = Y.index
    months, years = idx.month.values, idx.year.values
    n = len(idx)
    hol = holidays.month_shares(pd.date_range(idx[0],
                                              idx[-1] + pd.DateOffset(months=max(H)), freq="MS"))
    hol_m, hol_y = hol.index.month.values, hol.index.year.values
    hol_pos = {d: i for i, d in enumerate(hol.index)}
    hol_v = hol[FESTIVALS].values
    recs = []
    for code, s in enumerate(Y.columns):
        logy = np.log1p(Y[s].values.astype(float))
        cache: dict[int, tuple] = {}
        for i in range(MIN_HISTORY - 1, n):
            yr = int(years[i]) if months[i] == 12 else int(years[i]) - 1  # last complete year
            if yr not in cache:
                j = np.searchsorted(years, yr, side="right")
                sidx, used = seasonal_index(logy[:j], months[:j], years[:j])
                if used:  # mean festival share per calendar month over the index years
                    sel = np.isin(hol_y, used)
                    hbar = np.array([hol_v[sel & (hol_m == k)].mean(axis=0) for k in range(1, 13)])
                else:
                    hbar = np.zeros((12, len(FESTIVALS)))
                cache[yr] = (sidx, hbar)
            sidx, hbar = cache[yr]
            ds = logy[: i + 1] - sidx[months[: i + 1] - 1]
            w0 = ds[i - 2: i + 1]
            if np.isnan(w0).all():
                continue
            level = np.nanmean(w0)
            with np.errstate(invalid="ignore"):
                prev3 = ds[i - 5: i - 2]
                prev12 = ds[i - 14: i - 11]
                trend3 = level - np.nanmean(prev3) if not np.isnan(prev3).all() else np.nan
                trend12 = level - np.nanmean(prev12) if not np.isnan(prev12).all() else np.nan
            hp = hol_pos[idx[i]]
            h_origin = np.mean([hol_v[hp - k] - hbar[hol_m[hp - k] - 1] for k in range(3)], axis=0)
            row0 = dict(series=s, series_code=code, origin=idx[i], dev0=ds[i] - level,
                        dev1=ds[i - 1] - level, trend3=trend3, trend12=trend12)
            for f, v in zip(FESTIVALS, h_origin):
                row0[f"{f}_origin"] = v
            if covars is not None:
                for k, frame in covars.items():
                    row0[k] = frame[s].values[i]
            for h in H:
                mt = (months[i] - 1 + h) % 12
                base = level + sidx[mt]
                r = dict(row0, h=h, month_target=mt + 1, seas_target=sidx[mt], base=base,
                         target_month=idx[i] + pd.DateOffset(months=h),
                         target=(logy[i + h] - base) if i + h < n else np.nan)
                ht = hol_v[hp + h] - hbar[mt]
                for f, v in zip(FESTIVALS, ht):
                    r[f"{f}_target"] = v
                recs.append(r)
    out = pd.DataFrame.from_records(recs)
    out["series_code"] = out["series_code"].astype("int32")
    return out
