"""Accuracy tables, conformal intervals and coverage checks from the backtest forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, metrics

Z = {0.80: 1.2815515655446004, 0.95: 1.959963984540054}


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s + "-01")


def window_mask(ev: pd.DataFrame, window: str) -> pd.Series:
    """pre : origins PRE_EVAL_START..(COVID_START - 2 months), targets <= PRE_LAST_TARGET
       post: origins >= POST_EVAL_START (targets are after the masked months by construction)"""
    if window == "pre":
        return (ev["origin"] >= ts(config.PRE_EVAL_START)) & (ev["target_month"] <= ts(config.PRE_LAST_TARGET))
    if window == "post":
        return ev["origin"] >= ts(config.POST_EVAL_START)
    raise ValueError(window)


def combined_strategy(ev: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Forecast history of one COVID-handling policy.
    asis: everything from the as-is run.
    mask: pre-break rows of the as-is run (targets <= PRE_LAST_TARGET; masking changes nothing
          there) plus the mask run after reopening. Forecasts made into or out of the masked
          months do not exist under this policy, so they never enter interval calibration."""
    if strategy == "asis":
        return ev[ev["strategy"] == "asis"]
    pre = ev[(ev["strategy"] == "asis") & (ev["target_month"] <= ts(config.PRE_LAST_TARGET))]
    return pd.concat([pre, ev[ev["strategy"] == "mask"]], ignore_index=True)


def mase_scales(Y: pd.DataFrame) -> pd.Series:
    """Per-series MASE denominator: seasonal-naive MAE over the months before PRE_EVAL_START."""
    hist = Y.loc[: ts(config.PRE_EVAL_START) - pd.DateOffset(months=1)]
    return pd.Series({s: metrics.seasonal_naive_scale(hist[s].values) for s in Y.columns})


def accuracy_table(ev: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """Per (model, h): MAPE of Total, mean of the market MAPEs, mean MASE over all series."""
    ev = ev.assign(ape=(ev["forecast"] - ev["actual"]).abs() / ev["actual"] * 100.0,
                   ase=(ev["forecast"] - ev["actual"]).abs() / ev["series"].map(scales))
    per = ev.groupby(["model", "h", "series"]).agg(mape=("ape", "mean"), mase=("ase", "mean"),
                                                   n=("ape", "size")).reset_index()
    tot = per[per["series"] == "Total"].set_index(["model", "h"])
    mk = per[per["series"] != "Total"].groupby(["model", "h"])["mape"].mean()
    out = pd.DataFrame({"mape_total": tot["mape"], "mape_markets": mk,
                        "mase_all": per.groupby(["model", "h"])["mase"].mean(),
                        "n_origins": tot["n"]}).reset_index()
    return out


def overall(acc: pd.DataFrame) -> pd.DataFrame:
    """Average of the per-horizon values over h = 1..12."""
    return acc.groupby("model")[["mape_total", "mape_markets", "mase_all"]].mean().reset_index()


def selection_sensitivity(ev: pd.DataFrame, scales: pd.Series, first_origins=None) -> pd.DataFrame:
    """MASE per model (rows: first scored origin) when the scoring window starts later. `ev` holds
    the post-reopening forecasts; shows whether the selected model depends on where it starts."""
    first_origins = config.SENSITIVITY_ORIGINS if first_origins is None else first_origins
    rows = {}
    for o in first_origins:
        e = ev[ev["origin"] >= ts(o)]
        rows[o] = overall(accuracy_table(e, scales)).set_index("model")["mase_all"]
    return pd.DataFrame(rows).T.rename_axis("first_origin")


def win_rate(ev: pd.DataFrame, model: str, ref: str = "snaive") -> float:
    """Share (%) of (series, origin, h) cells where `model` has a smaller absolute error."""
    key = ["series", "origin", "h"]
    a = ev[ev["model"] == model].set_index(key)["forecast"]
    b = ev[ev["model"] == ref].set_index(key)["forecast"]
    y = ev[ev["model"] == ref].set_index(key)["actual"]
    a, b = a.align(b, join="inner")
    y = y.reindex(a.index)
    return float(((a - y).abs() < (b - y).abs()).mean() * 100.0)


def paired_block_bootstrap(ev: pd.DataFrame, model_a: str, model_b: str, block: int = 12,
                           n_boot: int = 2000, seed: int = config.SEED,
                           scales: pd.Series | None = None) -> dict:
    """Mean APE difference (a - b, percentage points) per origin, averaged over series and
    horizons, with a moving-block bootstrap over origins (errors of nearby origins overlap).
    With `scales` the difference is in scaled absolute error (the MASE numerator / denominator)."""
    denom = ev["actual"] / 100.0 if scales is None else ev["series"].map(scales)
    ev = ev.assign(ape=(ev["forecast"] - ev["actual"]).abs() / denom)
    per = ev[ev["model"].isin([model_a, model_b])].groupby(["model", "origin"])["ape"].mean().unstack(0)
    d = (per[model_a] - per[model_b]).dropna().sort_index().values
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, nb))
    means = np.array([np.concatenate([d[s:s + block] for s in row])[:n].mean() for row in starts])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"model_a": model_a, "model_b": model_b,
            "mean_diff_pp" if scales is None else "mean_diff_mase": float(d.mean()),
            "ci95_lo": float(lo), "ci95_hi": float(hi), "n_origins": int(n), "block": block}


# --------------------------------------------------------------------------- intervals
def add_conformal(ev: pd.DataFrame, levels=config.INTERVAL_LEVELS, min_calib=config.MIN_CALIB,
                  rolling=config.ROLLING_CALIB) -> pd.DataFrame:
    """For every forecast, an interval radius (log scale) from the absolute log errors of the
    SAME model/series/horizon whose target month was already observed at the forecast origin.
    'exp' uses all such residuals, 'roll' the most recent `rolling`. NaN when fewer than
    `min_calib` residuals exist. `ev` must hold one COVID-handling policy (combined_strategy)."""
    ev = ev.sort_values(["model", "series", "h", "origin"]).reset_index(drop=True)
    cols = {f"r{int(l * 100)}_{k}": np.full(len(ev), np.nan) for l in levels for k in ("exp", "roll")}
    ncal = np.zeros(len(ev), dtype=int)
    for _, g in ev.groupby(["model", "series", "h"], sort=False):
        idx = g.index.values
        origin = g["origin"].values
        target = g["target_month"].values
        abs_err = np.abs(g["err_log"].values)
        known = np.searchsorted(target, origin, side="right")  # residuals with target <= origin
        for j, k in enumerate(known):
            pool = abs_err[:k]
            pool = pool[~np.isnan(pool)]
            ncal[idx[j]] = len(pool)
            if len(pool) < min_calib:
                continue
            for l in levels:
                cols[f"r{int(l * 100)}_exp"][idx[j]] = metrics.conformal_quantile(pool, l)
                cols[f"r{int(l * 100)}_roll"][idx[j]] = metrics.conformal_quantile(pool[-rolling:], l)
    out = ev.assign(n_calib=ncal, **cols)
    return out


def coverage_table(evc: pd.DataFrame, levels=config.INTERVAL_LEVELS) -> pd.DataFrame:
    """Coverage (%) and median relative half-width (%) per model, calibration scheme, level."""
    rows = []
    for model, g in evc.groupby("model"):
        for l in levels:
            p = int(l * 100)
            for scheme in ("exp", "roll"):
                r = g[f"r{p}_{scheme}"]
                ok = r.notna() & np.isfinite(r) & g["err_log"].notna()
                if ok.sum() == 0:
                    continue
                rows.append(dict(model=model, scheme=scheme, level=p, n=int(ok.sum()),
                                 coverage=float((g.loc[ok, "err_log"].abs() <= r[ok]).mean() * 100),
                                 median_halfwidth_pct=float(np.expm1(r[ok]).median() * 100)))
            if g["se_log"].notna().any():
                ok = g["se_log"].notna() & g["err_log"].notna() & g[f"r{p}_exp"].notna()
                r = Z[l] * g.loc[ok, "se_log"]
                if ok.sum():
                    rows.append(dict(model=model, scheme="native", level=p, n=int(ok.sum()),
                                     coverage=float((g.loc[ok, "err_log"].abs() <= r).mean() * 100),
                                     median_halfwidth_pct=float(np.expm1(r).median() * 100)))
    return pd.DataFrame(rows)
