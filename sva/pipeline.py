"""Pipeline stages. Each stage reads data/raw or results/ and writes results/ (or models/)."""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from . import backtest, config, data, features

FORECASTS = "backtest_forecasts.csv.gz"


def load_inputs():
    arr = data.load_arrivals()
    series = data.forecast_series(arr)
    Y = arr[series]
    covars = features.covariate_frame(Y.index, series, data.load_fx(), data.load_changi())
    return Y, covars


def data_fingerprint() -> str:
    """One hash over the raw files the models read (order fixed)."""
    h = hashlib.sha256()
    for key in ["arrivals_by_residence", "exchange_rates_monthly_avg", "changi_air_traffic"]:
        h.update((config.RAW / f"{key}.csv").read_bytes())
    return h.hexdigest()


def write_json(name: str, obj) -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / name).write_text(json.dumps(obj, indent=2, default=str) + "\n",
                                       encoding="utf-8")


def read_json(name: str):
    return json.loads((config.RESULTS / name).read_text(encoding="utf-8"))


def stage_backtest(n_jobs: int = 8) -> pd.DataFrame:
    """Rolling-origin forecasts for every model. 'asis' runs over all origins (it is also the
    monitor's history); 'mask' runs over the post-reopening origins only (before the break the
    two strategies are the same computation)."""
    Y, covars = load_inputs()
    last_origin = Y.index[-2]
    t0 = time.time()
    asis = backtest.run_backtest(Y, covars, backtest.origin_range(config.FIRST_ORIGIN, last_origin),
                                 "asis", n_jobs=n_jobs)
    mask = backtest.run_backtest(Y, covars, backtest.origin_range(config.POST_EVAL_START, last_origin),
                                 "mask", n_jobs=n_jobs)
    fc = pd.concat([asis, mask], ignore_index=True)
    out = fc.copy()
    out["origin"] = out["origin"].dt.strftime("%Y-%m")
    out["target_month"] = out["target_month"].dt.strftime("%Y-%m")
    out["forecast_log"] = out["forecast_log"].round(6)
    out["se_log"] = out["se_log"].round(6)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.RESULTS / FORECASTS, index=False,
               compression={"method": "gzip", "mtime": 0})
    write_json("backtest_meta.json", {
        "data_fingerprint": data_fingerprint(), "series": list(Y.columns),
        "first_month": Y.index[0].strftime("%Y-%m"), "last_month": Y.index[-1].strftime("%Y-%m"),
        "n_rows": int(len(out)), "n_failed_fits": int(out["forecast_log"].isna().sum()),
        "asis_origins": [config.FIRST_ORIGIN, last_origin.strftime("%Y-%m")],
        "mask_origins": [config.POST_EVAL_START, last_origin.strftime("%Y-%m")],
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    })
    return fc


def load_forecasts() -> pd.DataFrame:
    fc = pd.read_csv(config.RESULTS / FORECASTS)
    fc["origin"] = pd.to_datetime(fc["origin"] + "-01")
    fc["target_month"] = pd.to_datetime(fc["target_month"] + "-01")
    return fc
