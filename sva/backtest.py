"""Rolling-origin backtest.

For every origin month T each model is refitted on data dated <= T only and forecasts T+1..T+12.
The history handed to the fitting code is physically truncated at T (`Y.loc[:T]`), and the
LightGBM training rows are those whose target month is <= T.

COVID handling ("strategy"):
  asis  the series is used as published, COVID months included
  mask  the months COVID_START..COVID_END are missing values for every fitted component
        (seasonal indices, ETS/SARIMA likelihood, LightGBM targets); snaive / snaive_drift
        have nothing to fit and are identical under both strategies
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features, models

H = config.HORIZONS
NAIVE_MODELS = ["snaive", "snaive_drift", "level_seasonal"]
STAT_MODELS = ["ets", "sarima"]
LGBM_MODELS = list(features.FEATURE_SETS)
ALL_MODELS = NAIVE_MODELS + STAT_MODELS + LGBM_MODELS


def _rows(model, series, origin, mean, se=None):
    se = [np.nan] * len(H) if se is None else se
    return [dict(model=model, series=series, origin=origin, h=h,
                 target_month=origin + pd.DateOffset(months=h), forecast_log=float(m),
                 se_log=float(s)) for h, m, s in zip(H, mean, se)]


def naive_forecasts(Y_raw: pd.DataFrame, Y_fit: pd.DataFrame, origins) -> list[dict]:
    out = []
    for s in Y_raw.columns:
        for T in origins:
            raw = Y_raw[s].loc[:T].values.astype(float)
            fit = Y_fit[s].loc[:T]
            out += _rows("snaive", s, T, models.snaive_log(np.log1p(raw), H))
            out += _rows("snaive_drift", s, T, models.snaive_drift_log(raw, H))
            out += _rows("level_seasonal", s, T, models.level_seasonal_log(
                np.log1p(fit.values.astype(float)), fit.index.month.values, fit.index.year.values, H))
    return out


def stat_forecasts_one_series(s: str, y_fit: pd.Series, origins, which=STAT_MODELS) -> list[dict]:
    """ETS and SARIMA for one series over all origins. SARIMA warm-starts from the previous fit.
    ETS always starts cold: warm-started, it stayed at a boundary for years on some series (zero
    iterations, log likelihood up to 60 below a cold start), which made this baseline look worse."""
    out = []
    start = {m: None for m in which}
    fn = {"ets": models.ets_log, "sarima": models.sarima_log}
    for T in origins:
        logy = np.log1p(y_fit.loc[:T].values.astype(float))
        for m in which:
            try:
                mean, se, params = fn[m](logy, H, start[m])
                start[m] = params if m == "sarima" else None
            except Exception:  # a failed fit is recorded as missing, never silently replaced
                mean, se, start[m] = [np.nan] * len(H), None, None
            out += _rows(m, s, T, mean, se)
    return out


def lgbm_forecasts(design: pd.DataFrame, origins, which=LGBM_MODELS) -> list[dict]:
    out = []
    has_target = design["target"].notna()
    for T in origins:
        train = design[has_target & (design["target_month"] <= T)]
        pred = design[design["origin"] == T]
        if pred.empty or len(train) < 200:
            continue
        for name in which:
            feats = features.FEATURE_SETS[name]
            model = models.fit_lgbm(train, feats)
            yhat = pred["base"].values + model.predict(pred[feats])
            for (s, h, tm), v in zip(pred[["series", "h", "target_month"]].itertuples(index=False),
                                     yhat):
                out.append(dict(model=name, series=s, origin=T, h=int(h), target_month=tm,
                                forecast_log=float(v), se_log=np.nan))
    return out


def run_backtest(Y_raw: pd.DataFrame, covars, origins, strategy: str = "asis",
                 model_list=ALL_MODELS, n_jobs: int = 1) -> pd.DataFrame:
    origins = list(origins)
    Y_fit = features.apply_mask(Y_raw, strategy == "mask")
    rows = []
    if any(m in model_list for m in NAIVE_MODELS):
        rows += [r for r in naive_forecasts(Y_raw, Y_fit, origins) if r["model"] in model_list]
    stat = [m for m in STAT_MODELS if m in model_list]
    if stat:
        if n_jobs == 1:
            parts = [stat_forecasts_one_series(s, Y_fit[s], origins, stat) for s in Y_fit.columns]
        else:
            from joblib import Parallel, delayed
            parts = Parallel(n_jobs=n_jobs)(
                delayed(stat_forecasts_one_series)(s, Y_fit[s], origins, stat) for s in Y_fit.columns)
        rows += [r for p in parts for r in p]
    lg = [m for m in LGBM_MODELS if m in model_list]
    if lg:
        rows += lgbm_forecasts(features.build_design(Y_fit, covars), origins, lg)
    out = pd.DataFrame.from_records(rows)
    out.insert(0, "strategy", strategy)
    return out


def attach_actuals(fc: pd.DataFrame, Y_raw: pd.DataFrame) -> pd.DataFrame:
    """Add forecast (level), actual and log error columns; rows without an actual are dropped."""
    long = Y_raw.stack().rename("actual").rename_axis(["target_month", "series"]).reset_index()
    out = fc.merge(long, on=["target_month", "series"], how="inner")
    out["forecast"] = np.expm1(out["forecast_log"])
    out["err_log"] = np.log1p(out["actual"]) - out["forecast_log"]
    return out


def origin_range(first: str, last) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(first + "-01") if isinstance(first, str) else first,
                         last, freq="MS")
