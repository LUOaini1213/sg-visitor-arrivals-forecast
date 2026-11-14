"""Drift monitor: one performance check and one input-data check, both runnable month by month.

Performance drift
  metric_t   = mean over series of |log error| of the 1-month-ahead forecasts for month t
  roll_t     = mean of metric over the last PERF_WINDOW months
  threshold  = mean + PERF_SIGMA x sd of roll over the reference months
  alarm      = roll_t > threshold
  The check for month t can only run once month t is published.

Data drift (needs only the newly published month, no forecast actuals)
  Out-of-band share: for each monitored input feature, the share of series whose newest value
  lies outside the central 99% band of the previous REF_MONTHS months; alarm when the worst
  feature exceeds TAIL_ALARM percent of series. The textbook alternative (PSI > 0.25 against a
  fixed training-time reference) is computed alongside; in the backtest it alarms almost every
  month before the break, so it is reported but not used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

PERF_WINDOW = 3
PERF_SIGMA = 3.0
DATA_WINDOW = 6
PSI_ALARM = 0.25
REF_MONTHS = 36
TAIL_Q = 0.005
TAIL_ALARM = 25.0   # percent of series; set after seeing this backtest (pre-break maximum is reported)
DRIFT_FEATURES = ["dev0", "trend3", "trend12", "fx_yoy"]


def monthly_metric(ev_h1: pd.DataFrame) -> pd.Series:
    """ev_h1: rows of one model at h = 1 with columns target_month, err_log."""
    return ev_h1.assign(a=ev_h1["err_log"].abs()).groupby("target_month")["a"].mean().sort_index()


def performance_threshold(metric_ref: pd.Series) -> float:
    roll = metric_ref.rolling(PERF_WINDOW).mean().dropna()
    return float(roll.mean() + PERF_SIGMA * roll.std(ddof=1))


def performance_monitor(metric: pd.Series, ref_end: pd.Timestamp) -> pd.DataFrame:
    """Reference = months <= ref_end. Alarms are evaluated for months after ref_end."""
    thr = performance_threshold(metric.loc[:ref_end])
    roll = metric.rolling(PERF_WINDOW).mean()
    out = pd.DataFrame({"metric": metric, "roll": roll, "threshold": thr})
    out["alarm"] = (out["roll"] > thr) & (out.index > ref_end)
    return out


def tail_share_row(design_h1: pd.DataFrame, T, features=DRIFT_FEATURES) -> dict:
    """Out-of-band share at origin T: for each feature, the % of series whose value at T lies
    outside the central 99% band of the REF_MONTHS origins before T; alarm on the worst feature."""
    origins = np.array(sorted(design_h1["origin"].unique()))
    ref_o = origins[origins < T][-REF_MONTHS:]
    ref = design_h1[design_h1["origin"].isin(ref_o)]
    cur = design_h1[design_h1["origin"] == T]
    row = {}
    for f in features:
        r = ref[f].dropna().values
        if len(r) < 50 or cur[f].notna().sum() == 0:
            row[f"tail_{f}"] = np.nan
            continue
        lo, hi = np.quantile(r, [TAIL_Q, 1 - TAIL_Q])
        c = cur[f].dropna()
        row[f"tail_{f}"] = float(((c < lo) | (c > hi)).mean() * 100)
    vals = [v for v in row.values() if not np.isnan(v)]
    row["tail_max"] = float(max(vals)) if vals else np.nan
    row["alarm"] = bool(vals and row["tail_max"] > TAIL_ALARM)
    return row


def psi_fixed_reference(design_h1: pd.DataFrame, ref_end, T, features=DRIFT_FEATURES) -> float:
    """Textbook variant kept for comparison: PSI of the last DATA_WINDOW origins (all series
    pooled) against the fixed reference origins <= ref_end; worst feature."""
    origins = np.array(sorted(design_h1["origin"].unique()))
    win = origins[origins <= T][-DATA_WINDOW:]
    ref = design_h1[design_h1["origin"] <= ref_end]
    cur = design_h1[design_h1["origin"].isin(win)]
    return float(max(metrics.psi(ref[f].values, cur[f].values) for f in features))


def data_drift_monitor(design_h1: pd.DataFrame, ref_end: pd.Timestamp,
                       features=DRIFT_FEATURES) -> pd.DataFrame:
    """design_h1: feature rows at h = 1 (one per series and origin). Scores every origin after
    ref_end with the out-of-band rule (the alarm) and the fixed-reference PSI (for comparison)."""
    rows = []
    for T in sorted(design_h1.loc[design_h1["origin"] > ref_end, "origin"].unique()):
        r = tail_share_row(design_h1, T, features)
        r["psi_max"] = psi_fixed_reference(design_h1, ref_end, T, features)
        r["psi_alarm"] = bool(r["psi_max"] > PSI_ALARM)
        rows.append(dict(month=T, **r))
    return pd.DataFrame(rows).set_index("month")


def alarm_summary(alarm: pd.Series, break_month: pd.Timestamp) -> dict:
    """Where the alarms fall relative to the known break (for the backtest write-up)."""
    before = alarm.loc[: break_month - pd.DateOffset(months=1)]
    after = alarm.loc[break_month:]
    first_after = after[after].index.min() if after.any() else None
    last_alarm = alarm[alarm].index.max() if alarm.any() else None
    return {
        "months_checked_before_break": int(len(before)),
        "alarms_before_break": int(before.sum()),
        "alarm_months_before_break": [d.strftime("%Y-%m") for d in before[before].index],
        "first_alarm_from_break": first_after.strftime("%Y-%m") if first_after is not None else None,
        "last_alarm": last_alarm.strftime("%Y-%m") if last_alarm is not None else None,
        "alarm_months_from_break": int(after.sum()),
    }
