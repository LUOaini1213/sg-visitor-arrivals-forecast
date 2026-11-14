"""Retrain / score / monitor a persisted model (the operational path behind sva/cli.py).

An artifact is a directory:
  meta.json             model name, COVID policy, training cutoff, data fingerprint, versions
  model.txt             LightGBM booster (lgbm_* models)   | params.json for ets / sarima
  calibration.json      interval radii per series and horizon (from backtest residuals)
  drift_reference.json  performance threshold for the monitor (from backtest residuals)
Scoring never refits: LightGBM predicts with the saved booster, ETS/SARIMA run the Kalman
filter with the saved parameters, the naive models have no parameters.
"""
from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, config, evaluation, features, metrics, models, monitor, pipeline

H = config.HORIZONS


def _versions() -> dict:
    import lightgbm
    import statsmodels
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "lightgbm": lightgbm.__version__, "statsmodels": statsmodels.__version__}


def _clean_origin(o: pd.Series) -> pd.Series:
    """Origins whose 15-month feature window does not touch the masked months."""
    return (o < evaluation.ts(config.COVID_START)) | (o >= evaluation.ts(config.POST_EVAL_START)
                                                      + pd.DateOffset(months=3))


def calibration_from_backtest(evm: pd.DataFrame, model: str, cutoff: pd.Timestamp) -> dict:
    """Radii (log scale) per series and horizon from the most recent ROLLING_CALIB residuals of
    `model` whose target month is <= cutoff. evm = evaluation.combined_strategy(..., policy)."""
    g = evm[(evm["model"] == model) & (evm["target_month"] <= cutoff)].sort_values("origin")
    out: dict = {}
    for (s, h), gg in g.groupby(["series", "h"]):
        pool = gg["err_log"].abs().dropna().values[-config.ROLLING_CALIB:]
        out.setdefault(s, {})[str(h)] = {
            "n": int(len(pool)),
            **{f"r{int(l * 100)}": (metrics.conformal_quantile(pool, l)
                                    if len(pool) >= config.MIN_CALIB else None)
               for l in config.INTERVAL_LEVELS}}
    return out


def retrain(model: str, cutoff: str | None = None, strategy: str = "mask",
            out_dir: Path | None = None, evm: pd.DataFrame | None = None) -> Path:
    Y, covars = pipeline.load_inputs()
    T = Y.index[-1] if cutoff is None else evaluation.ts(cutoff)
    Y, covars = Y.loc[:T], {k: v.loc[:T] for k, v in covars.items()}
    Y_fit = features.apply_mask(Y, strategy == "mask")
    out_dir = Path(out_dir) if out_dir else config.MODELS / f"{model}_{T.strftime('%Y%m')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "strategy": strategy, "cutoff": T.strftime("%Y-%m"),
            "series": list(Y.columns), "data_fingerprint": pipeline.data_fingerprint(),
            "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "versions": _versions(), "horizons": H}
    design = features.build_design(Y_fit, covars)
    if model in features.FEATURE_SETS:
        feats = features.FEATURE_SETS[model]
        train = design[design["target"].notna()]
        fitted = models.fit_lgbm(train, feats)
        fitted.booster_.save_model(str(out_dir / "model.txt"))
        meta.update(features=feats, n_train_rows=int(len(train)), lgbm_params=models.LGBM_PARAMS,
                    last_train_target=train["target_month"].max().strftime("%Y-%m"))
    elif model in backtest.STAT_MODELS:
        fn = {"ets": models.ets_log, "sarima": models.sarima_log}[model]
        params = {s: [float(p) for p in fn(np.log1p(Y_fit[s].values.astype(float)), H)[2]]
                  for s in Y.columns}
        (out_dir / "params.json").write_text(json.dumps(params, indent=1) + "\n")
    elif model not in backtest.NAIVE_MODELS:
        raise ValueError(f"unknown model {model!r}")
    if evm is not None:
        (out_dir / "calibration.json").write_text(
            json.dumps(calibration_from_backtest(evm, model, T), indent=1) + "\n")
        h1 = evm[(evm["model"] == model) & (evm["h"] == 1) & (evm["target_month"] <= T)]
        metric = monitor.monthly_metric(h1)
        metric = metric[_clean_origin(pd.Series(metric.index, index=metric.index))].iloc[-36:]
        perf = {"threshold": monitor.performance_threshold(metric), "n_reference_months": int(len(metric)),
                "reference_mean": float(metric.mean())}
    else:
        perf = None
    (out_dir / "drift_reference.json").write_text(json.dumps({"performance": perf}) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def _predict_log(art: Path, meta: dict, Y: pd.DataFrame, covars, T: pd.Timestamp) -> pd.DataFrame:
    """log1p forecasts (rows: series, h) at origin T with the frozen artifact."""
    model = meta["model"]
    mask = meta["strategy"] == "mask"
    Yt, ct = Y.loc[:T], {k: v.loc[:T] for k, v in covars.items()}
    Y_fit = features.apply_mask(Yt, mask)
    rows = []
    if model in features.FEATURE_SETS:
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(art / "model.txt"))
        d = features.build_design(Y_fit, ct)
        p = d[d["origin"] == T]
        yhat = p["base"].values + booster.predict(p[meta["features"]])
        return pd.DataFrame({"series": p["series"].values, "h": p["h"].values, "forecast_log": yhat})
    if model in backtest.STAT_MODELS:
        params = json.loads((art / "params.json").read_text())
        from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        for s in Yt.columns:
            logy = np.log1p(Y_fit[s].values.astype(float))
            m = (SARIMAX(logy, order=(0, 1, 1), seasonal_order=(0, 1, 1, config.SEASON)) if model == "sarima"
                 else ExponentialSmoothing(logy, trend=True, damped_trend=True, seasonal=config.SEASON,
                                           initialization_method="concentrated"))
            mean = np.asarray(m.smooth(params[s]).get_forecast(max(H)).predicted_mean)
            rows += [dict(series=s, h=h, forecast_log=float(mean[h - 1])) for h in H]
        return pd.DataFrame(rows)
    fc = backtest.run_backtest(Yt, ct, [T], meta["strategy"], [model])
    return fc[["series", "h", "forecast_log"]]


def score(art: Path, origin: str | None = None) -> pd.DataFrame:
    art = Path(art)
    meta = json.loads((art / "meta.json").read_text())
    Y, covars = pipeline.load_inputs()
    if list(Y.columns) != meta["series"]:
        raise ValueError("series in the data do not match the artifact")
    T = Y.index[-1] if origin is None else evaluation.ts(origin)
    if T < evaluation.ts(meta["cutoff"]):
        raise ValueError("scoring origin is before the training cutoff")
    out = _predict_log(art, meta, Y, covars, T)
    out.insert(1, "origin", T.strftime("%Y-%m"))
    out["target_month"] = [(T + pd.DateOffset(months=int(h))).strftime("%Y-%m") for h in out["h"]]
    out["forecast"] = np.expm1(out["forecast_log"]).round(0)
    cal_p = art / "calibration.json"
    cal = json.loads(cal_p.read_text()) if cal_p.exists() else {}
    for lvl in config.INTERVAL_LEVELS:
        p = int(lvl * 100)
        r = np.array([(cal.get(s, {}).get(str(h), {}) or {}).get(f"r{p}") or np.nan
                      for s, h in zip(out["series"], out["h"])], dtype=float)
        out[f"lo{p}"] = np.expm1(out["forecast_log"] - r).round(0)
        out[f"hi{p}"] = np.expm1(out["forecast_log"] + r).round(0)
    out["model"] = meta["model"]
    out["trained_cutoff"] = meta["cutoff"]
    return out.drop(columns="forecast_log")


def monitor_status(art: Path) -> dict:
    """Run both drift checks for a frozen artifact against the data currently in data/raw."""
    art = Path(art)
    meta = json.loads((art / "meta.json").read_text())
    ref = json.loads((art / "drift_reference.json").read_text())
    Y, covars = pipeline.load_inputs()
    cutoff = evaluation.ts(meta["cutoff"])
    design = features.build_design(features.apply_mask(Y, meta["strategy"] == "mask"), covars)
    d1 = design[design["h"] == 1]
    data_row = monitor.tail_share_row(d1, Y.index[-1])
    status = {"artifact": art.name, "model": meta["model"], "trained_cutoff": meta["cutoff"],
              "data_last_month": Y.index[-1].strftime("%Y-%m"),
              "data_fingerprint_changed": pipeline.data_fingerprint() != meta["data_fingerprint"],
              "data_drift": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in data_row.items()}}
    live = [T for T in Y.index if cutoff <= T < Y.index[-1]]
    perf = ref.get("performance")
    if live and perf:
        rows = []
        for T in live:
            p = _predict_log(art, meta, Y, covars, T)
            p = p[p["h"] == 1]
            tgt = T + pd.DateOffset(months=1)
            act = np.log1p(Y.loc[tgt, p["series"].values].values.astype(float))
            rows.append(dict(month=tgt, metric=float(np.mean(np.abs(act - p["forecast_log"].values)))))
        m = pd.DataFrame(rows).set_index("month")["metric"]
        roll = m.rolling(monitor.PERF_WINDOW).mean()
        status["performance"] = {
            "threshold": round(perf["threshold"], 4), "months_live": int(len(m)),
            "metric_by_month": {d.strftime("%Y-%m"): round(v, 4) for d, v in m.items()},
            "latest_roll": None if np.isnan(roll.iloc[-1]) else round(float(roll.iloc[-1]), 4),
            "alarm_months": [d.strftime("%Y-%m") for d, v in roll.items() if v > perf["threshold"]],
        }
    else:
        status["performance"] = {"months_live": 0, "note": "no published month after the training cutoff"}
    alarms = bool(data_row["alarm"]) or bool(status["performance"].get("alarm_months"))
    status["recommendation"] = ("investigate; retrain or recalibrate if the cause is a real shift"
                                if alarms else "no action")
    return status
