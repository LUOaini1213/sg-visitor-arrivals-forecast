"""Forecasters. Every function takes a history that ENDS AT THE FORECAST ORIGIN and returns
log1p-scale forecasts for horizons 1..H. Nothing here can see data after the origin unless the
caller passes it in; tests/test_leakage.py checks the callers.

Baselines
  snaive          y[t+h] = y[t+h-12]
  snaive_drift    y[t+h-12] x (sum of last 3 months / sum of the same 3 months a year earlier)
  level_seasonal  recent deseasonalised level (last 3 months) x seasonal index of the target month
  ets             additive damped-trend + seasonal exponential smoothing on log1p (state space)
  sarima          SARIMA(0,1,1)(0,1,1)12 on log1p ("airline model"), fixed order, no search
ML
  lgbm_*          one global LightGBM over all series and horizons, predicting the log residual
                  on top of level_seasonal (see sva/features.py)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config

S = config.SEASON


# --------------------------------------------------------------------------- seasonal index
def seasonal_index(logy: np.ndarray, months: np.ndarray, years: np.ndarray,
                   max_years: int = 5) -> tuple[np.ndarray, list[int]]:
    """Log seasonal factors (length 12, mean 0) from the most recent `max_years` calendar years
    that are complete and fully observed (no NaN) in the given history.
    Returns (factors, years_used); factors are zeros if no such year exists."""
    used: list[int] = []
    rows = []
    for yr in sorted(set(years.tolist()), reverse=True):
        sel = years == yr
        if sel.sum() == 12 and not np.isnan(logy[sel]).any():
            v = logy[sel][np.argsort(months[sel])]
            rows.append(v - v.mean())
            used.append(int(yr))
            if len(used) == max_years:
                break
    if not rows:
        return np.zeros(12), []
    return np.mean(rows, axis=0), used


def level_seasonal_log(logy: np.ndarray, months: np.ndarray, years: np.ndarray,
                       horizons: list[int]) -> np.ndarray:
    """log1p forecasts: mean deseasonalised level of the last 3 months + target-month factor."""
    s, _ = seasonal_index(logy, months, years)
    last = logy[-3:] - s[months[-3:] - 1]
    if np.isnan(last).all():
        return np.full(len(horizons), np.nan)
    level = np.nanmean(last)
    m_last = months[-1]
    tgt = np.array([(m_last - 1 + h) % 12 for h in horizons])
    return level + s[tgt]


# --------------------------------------------------------------------------- naive family
def snaive_log(logy_raw: np.ndarray, horizons: list[int]) -> np.ndarray:
    n = len(logy_raw)
    return np.array([logy_raw[n - S + h - 1] for h in horizons])  # index of month t+h-12


def snaive_drift_log(y_raw: np.ndarray, horizons: list[int]) -> np.ndarray:
    n = len(y_raw)
    ratio = y_raw[n - 3:].sum() / y_raw[n - 3 - S:n - S].sum()
    return np.log1p(np.array([y_raw[n - S + h - 1] for h in horizons]) * ratio)


# --------------------------------------------------------------------------- statsmodels
def _fit_quiet(model, start_params=None, maxiter=60):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return model.fit(start_params=start_params, disp=False, maxiter=maxiter)
        except Exception:
            return model.fit(disp=False, maxiter=maxiter)


def sarima_log(logy: np.ndarray, horizons: list[int], start_params=None):
    """Returns (mean, se, params) on the log1p scale. NaN in logy is treated as missing by the
    Kalman filter, which is how the COVID mask enters this model."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    m = SARIMAX(logy, order=(0, 1, 1), seasonal_order=(0, 1, 1, S))
    res = _fit_quiet(m, start_params)
    fc = res.get_forecast(max(horizons))
    idx = np.array(horizons) - 1
    return np.asarray(fc.predicted_mean)[idx], np.asarray(fc.se_mean)[idx], res.params


def ets_log(logy: np.ndarray, horizons: list[int], start_params=None):
    """Additive damped-trend seasonal exponential smoothing in state-space form (handles NaN)."""
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    m = ExponentialSmoothing(logy, trend=True, damped_trend=True, seasonal=S,
                             initialization_method="concentrated")
    res = _fit_quiet(m, start_params)
    fc = res.get_forecast(max(horizons))
    idx = np.array(horizons) - 1
    return np.asarray(fc.predicted_mean)[idx], np.asarray(fc.se_mean)[idx], res.params


# --------------------------------------------------------------------------- LightGBM
LGBM_PARAMS = dict(  # fixed a priori; not tuned on any evaluation window
    objective="regression", n_estimators=300, learning_rate=0.03, num_leaves=8,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, random_state=config.SEED, n_jobs=1, verbose=-1,
    deterministic=True, force_row_wise=True,
)


def fit_lgbm(train: pd.DataFrame, features: list[str]):
    import lightgbm as lgb
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(train[features], train["target"], categorical_feature=["series_code"])
    return model
