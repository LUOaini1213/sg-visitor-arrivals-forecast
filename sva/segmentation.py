"""Source-market segmentation (seasonality shape, recovery) and the scoped business question:
which markets carry visitor days in the low months?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

from . import config

PROFILE_YEARS = [2015, 2016, 2017, 2018, 2019]
MIN_2019_ARRIVALS = 50_000
K_RANGE = [2, 3, 4, 5, 6]
N_LOW_MONTHS = 4
LOW_MONTH_YEARS = (2013, 2019)       # pre-COVID years used to define the low months
LOS_YEARS = (2013, 2015)             # coverage of the STB visitor-days-by-market table
STB_AGGREGATES = ["ASEAN", "Scandinavia"]   # aggregate rows in that table, not single markets


def per_day(x: pd.DataFrame | pd.Series):
    return x.div(x.index.days_in_month, axis=0)


def seasonal_profiles(arr: pd.DataFrame, markets: list[str], years=PROFILE_YEARS) -> pd.DataFrame:
    """market x 12: arrivals per day in each calendar month relative to that year's mean,
    averaged over `years` (1.0 = an average month)."""
    out = {}
    for m in markets:
        rows = []
        for y in years:
            v = per_day(arr.loc[str(y), m])
            rows.append((v / v.mean()).values)
        out[m] = np.mean(rows, axis=0)
    return pd.DataFrame(out, index=range(1, 13)).T


def _cluster(X: np.ndarray, k: int) -> np.ndarray:
    """Ward hierarchical clustering cut at k clusters (deterministic, no random start)."""
    return fcluster(linkage(X, method="ward"), t=k, criterion="maxclust")


def cluster_profiles(profiles: pd.DataFrame) -> dict:
    """Ward clustering on the 12 seasonal ratios; k chosen by silhouette over K_RANGE."""
    X = profiles.values
    sil = {k: float(silhouette_score(X, _cluster(X, k))) for k in K_RANGE}
    k = max(sil, key=sil.get)
    labels = _cluster(X, k)
    # relabel clusters by size (largest = 1) so output is stable across library versions
    order = pd.Series(labels).value_counts().sort_values(ascending=False, kind="stable").index
    remap = {old: new + 1 for new, old in enumerate(order)}
    return {"k": k, "silhouette": sil,
            "labels": pd.Series([remap[l] for l in labels], index=profiles.index, name="cluster")}


def leave_one_year_out_ari(arr: pd.DataFrame, markets: list[str], labels: pd.Series, k: int) -> list[float]:
    out = []
    for drop in PROFILE_YEARS:
        p = seasonal_profiles(arr, markets, [y for y in PROFILE_YEARS if y != drop])
        out.append(float(adjusted_rand_score(labels.values, _cluster(p.values, k))))
    return out


def recovery_table(arr: pd.DataFrame, markets: list[str]) -> pd.DataFrame:
    """Latest 12 months vs calendar 2019, and the first month (from reopening) in which the
    trailing 3 months reached 90% of the same 3 months of 2019."""
    last12 = arr[markets].iloc[-12:].sum()
    base = arr.loc["2019", markets].sum()
    rows = []
    post = arr.loc[pd.Timestamp(config.COVID_END + "-01") + pd.DateOffset(months=3):]
    for m in markets:
        hit = None
        for t in post.index:
            cur = arr[m].loc[t - pd.DateOffset(months=2): t].sum()
            ref = sum(arr[m].loc[pd.Timestamp(2019, (t - pd.DateOffset(months=k)).month, 1)] for k in range(3))
            if cur >= 0.9 * ref:
                hit = t.strftime("%Y-%m")
                break
        rows.append(dict(market=m, arrivals_2019=float(base[m]), arrivals_last12=float(last12[m]),
                         recovery_pct=float(last12[m] / base[m] * 100), first_month_at_90pct=hit))
    return pd.DataFrame(rows).set_index("market")


# --------------------------------------------------------------------------- low months
def low_months(total_vd: pd.Series, years=LOW_MONTH_YEARS, n=N_LOW_MONTHS) -> tuple[list[int], pd.Series]:
    """The n calendar months with the lowest visitor days per day (index 1.0 = average month),
    averaged over the given years."""
    v = per_day(total_vd.loc[str(years[0]): str(years[1])])
    idx = (v / v.groupby(v.index.year).transform("mean")).groupby(v.index.month).mean()
    return sorted(idx.nsmallest(n).index.tolist()), idx


def measured_low_month_shares(market_vd: pd.DataFrame, total_vd: pd.Series, low: list[int]) -> pd.DataFrame:
    """2013-2015, measured: each market's share of visitor days in the low months and in the
    other months; over_index = low share / other share."""
    mv = market_vd.drop(columns=[c for c in STB_AGGREGATES if c in market_vd.columns])
    tot = total_vd.reindex(mv.index)
    is_low = mv.index.month.isin(low)
    out = pd.DataFrame({
        "vd_low": mv[is_low].sum(), "vd_other": mv[~is_low].sum(),
        "share_low_pct": mv[is_low].sum() / tot[is_low].sum() * 100,
        "share_other_pct": mv[~is_low].sum() / tot[~is_low].sum() * 100,
    })
    out["over_index"] = out["share_low_pct"] / out["share_other_pct"]
    return out.sort_values("share_low_pct", ascending=False)


def estimated_recent_shares(arr: pd.DataFrame, market_vd: pd.DataFrame, total_vd: pd.Series,
                            low: list[int], months: int = 24) -> tuple[pd.DataFrame, dict]:
    """Latest `months` months, ESTIMATED: arrivals x the market's 2013-2015 average length of
    stay for that calendar month (visitor days / arrivals). Markets outside the STB table are
    pooled as 'Other markets'. The check dict compares the summed estimate with the published
    total visitor days, i.e. how wrong the fixed-length-of-stay assumption is in aggregate."""
    mv = market_vd.drop(columns=[c for c in STB_AGGREGATES if c in market_vd.columns])
    cov = list(mv.columns)
    a0 = arr.loc[mv.index]
    los = (mv.groupby(mv.index.month).sum() / a0[cov].groupby(a0.index.month).sum())
    oth_vd = total_vd.reindex(mv.index) - mv.sum(axis=1)
    oth_arr = a0["Total"] - a0[cov].sum(axis=1)
    los["Other markets"] = oth_vd.groupby(oth_vd.index.month).sum() / oth_arr.groupby(oth_arr.index.month).sum()
    recent = arr.iloc[-months:]
    A = recent[cov].copy()
    A["Other markets"] = recent["Total"] - recent[cov].sum(axis=1)
    est = A * los.reindex(A.index.month).values
    pub = total_vd.reindex(A.index)
    ratio = est.sum(axis=1) / pub
    is_low = A.index.month.isin(low)
    out = pd.DataFrame({
        "share_low_pct": est[is_low].sum() / est[is_low].values.sum() * 100,
        "share_other_pct": est[~is_low].sum() / est[~is_low].values.sum() * 100,
    })
    out["over_index"] = out["share_low_pct"] / out["share_other_pct"]
    check = {"first_month": A.index[0].strftime("%Y-%m"), "last_month": A.index[-1].strftime("%Y-%m"),
             "est_over_published_mean": float(ratio.mean()),
             "est_over_published_min": float(ratio.min()), "est_over_published_max": float(ratio.max()),
             "est_over_published_low_months": float(est[is_low].values.sum() / pub[is_low].sum()),
             "est_over_published_other_months": float(est[~is_low].values.sum() / pub[~is_low].sum())}
    return out.sort_values("share_low_pct", ascending=False), check
