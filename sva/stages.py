"""Analysis stages after the backtest: evaluation, segmentation, context, monitor, serving.
Each writes plain CSV/JSON under results/; sva/report.py only reads those files."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import backtest, config, data, evaluation as E, features, monitor, pipeline, segmentation as sg
from . import serve, sql_layer

R = config.RESULTS
ML = list(features.FEATURE_SETS)
BASELINES = backtest.NAIVE_MODELS + backtest.STAT_MODELS


def _ev():
    Y, covars = pipeline.load_inputs()
    return Y, covars, backtest.attach_actuals(pipeline.load_forecasts(), Y)


def _best(overall: pd.DataFrame, among: list[str], col: str = "mase_all") -> str:
    o = overall[overall["model"].isin(among)]
    return str(o.loc[o[col].idxmin(), "model"])


def stage_evaluate() -> dict:
    Y, _, ev = _ev()
    scales = E.mase_scales(Y)
    by_h, ov = [], []
    cells = {("pre", "asis"): None, ("post", "asis"): None, ("post", "mask"): None}
    for (w, st) in cells:
        e = ev[(ev["strategy"] == st) & E.window_mask(ev, w)]
        cells[(w, st)] = e
        acc = E.accuracy_table(e, scales)
        by_h.append(acc.assign(window=w, strategy=st))
        ov.append(E.overall(acc).assign(window=w, strategy=st))
    by_h = pd.concat(by_h, ignore_index=True)
    ov = pd.concat(ov, ignore_index=True)
    by_h.round(4).to_csv(R / "accuracy_by_horizon.csv", index=False)
    ov.round(4).to_csv(R / "accuracy_overall.csv", index=False)

    pm = cells[("post", "mask")]
    yr = pm.assign(ape=(pm["forecast"] - pm["actual"]).abs() / pm["actual"] * 100,
                   target_year=pm["target_month"].dt.year)
    yr = yr.groupby(["model", "target_year"])["ape"].mean().unstack().round(4)
    yr.to_csv(R / "accuracy_post_by_target_year.csv")

    ov_pre = ov[(ov["window"] == "pre")]
    ov_post = ov[(ov["window"] == "post") & (ov["strategy"] == "mask")]
    comp = {
        "selection_metric": "mase_all (mean over 16 series and h = 1..12)",
        "pre": {"best_baseline": _best(ov_pre, BASELINES), "best_ml": _best(ov_pre, ML)},
        "post_mask": {"best_baseline": _best(ov_post, BASELINES), "best_ml": _best(ov_post, ML)},
    }
    comp["champion"] = _best(ov_post, BASELINES + ML)
    for key, e in (("pre", cells[("pre", "asis")]), ("post_mask", pm)):
        c = comp[key]
        c["bootstrap_ml_minus_baseline"] = E.paired_block_bootstrap(e, c["best_ml"], c["best_baseline"])
        c["bootstrap_mase_ml_minus_baseline"] = E.paired_block_bootstrap(
            e, c["best_ml"], c["best_baseline"], scales=scales)
        c["win_rate_vs_snaive_pct"] = {m: round(E.win_rate(e, m), 2)
                                       for m in BASELINES + ML if m != "snaive"}
        c["n_cells"] = int(len(e[e["model"] == "snaive"]))
    pipeline.write_json("comparisons.json", comp)
    E.selection_sensitivity(pm, scales).round(4).to_csv(R / "selection_sensitivity.csv")

    cov = []
    for policy in ("asis", "mask"):
        evc = E.add_conformal(E.combined_strategy(ev, policy))
        for w in ("pre", "post"):
            if policy == "asis" and w == "pre":
                continue  # identical to mask/pre by construction
            sub = evc[E.window_mask(evc, w)]
            cov.append(E.coverage_table(sub).assign(policy=policy, window=w,
                                                    n_forecasts=int((sub["model"] == "snaive").sum())))
        if policy == "mask":
            sub = evc[E.window_mask(evc, "post") & (evc["model"] == comp["champion"])]
            rows = []
            for y, g in sub.groupby(sub["target_month"].dt.year):
                ok = g["r80_roll"].notna()
                rows.append(dict(target_year=int(y), n=int(ok.sum()),
                                 cov80_roll=float((g.loc[ok, "err_log"].abs() <= g.loc[ok, "r80_roll"]).mean() * 100),
                                 cov95_roll=float((g.loc[ok, "err_log"].abs() <= g.loc[ok, "r95_roll"]).mean() * 100)))
            pd.DataFrame(rows).round(4).to_csv(R / "coverage_champion_by_target_year.csv", index=False)
    pd.concat(cov, ignore_index=True).round(4).to_csv(R / "interval_coverage.csv", index=False)
    return comp


def stage_segmentation() -> None:
    arr = data.load_arrivals()
    ind = data.individual_markets()
    markets = [m for m in ind if arr.loc["2019", m].sum() >= sg.MIN_2019_ARRIVALS]
    prof = sg.seasonal_profiles(arr, markets)
    cl = sg.cluster_profiles(prof)
    ari = sg.leave_one_year_out_ari(arr, markets, cl["labels"], cl["k"])
    rec = sg.recovery_table(arr, markets)
    out = prof.round(4)
    out.columns = [f"m{c:02d}" for c in out.columns]
    out.insert(0, "cluster", cl["labels"])
    out["peak_month"] = prof.values.argmax(axis=1) + 1
    out["amplitude"] = (prof.max(axis=1) - prof.min(axis=1)).round(4)
    out = out.join(rec.round(2))
    out.index.name = "market"
    out.to_csv(R / "segmentation_markets.csv")
    centres = prof.groupby(cl["labels"]).mean()
    tv = data.load_visitor_days()
    low, idx = sg.low_months(tv)
    low_recent, _ = sg.low_months(tv, (2024, 2025))
    mv = data.load_market_visitor_days()
    meas = sg.measured_low_month_shares(mv, tv, low)
    est, check = sg.estimated_recent_shares(arr, mv, tv, low)
    meas.round(4).rename_axis("market").to_csv(R / "low_month_shares_measured_2013_2015.csv")
    est.round(4).rename_axis("market").to_csv(R / "low_month_shares_estimated_recent.csv")
    covered = mv.drop(columns=sg.STB_AGGREGATES).sum(axis=1) / tv.reindex(mv.index)
    summary = {
        "n_markets": len(markets), "min_2019_arrivals": sg.MIN_2019_ARRIVALS,
        "profile_years": sg.PROFILE_YEARS, "k": cl["k"],
        "silhouette_by_k": {str(k): round(v, 4) for k, v in cl["silhouette"].items()},
        "leave_one_year_out_ari": [round(a, 4) for a in ari],
        "clusters": {str(c): {"markets": list(cl["labels"][cl["labels"] == c].index),
                              "peak_months": [int(i) for i in centres.loc[c].nlargest(2).index],
                              "trough_months": [int(i) for i in centres.loc[c].nsmallest(2).index],
                              "centre": [round(float(v), 3) for v in centres.loc[c]],
                              "median_recovery_pct": round(float(rec.loc[cl["labels"] == c, "recovery_pct"].median()), 2)}
                     for c in sorted(cl["labels"].unique())},
        "recovery_total_pct": round(float(arr["Total"].iloc[-12:].sum() / arr.loc["2019", "Total"].sum() * 100), 2),
        "recovery_window": [arr.index[-12].strftime("%Y-%m"), arr.index[-1].strftime("%Y-%m")],
        "n_markets_above_2019": int((rec["recovery_pct"] >= 100).sum()),
        "low_months": low, "low_months_recent_2024_2025": low_recent,
        "low_month_index": {str(k): round(float(v), 4) for k, v in idx.items()},
        "stb_table_coverage_of_total_vd_pct": round(float(covered.mean() * 100), 2),
        "estimate_check": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in check.items()},
    }
    pipeline.write_json("segmentation_summary.json", summary)
    con = sql_layer.build_db(arr, markets, mv, tv, low)
    sql_layer.run(con, "recovery_vs_2019").round(4).to_csv(R / "sql_recovery_vs_2019.csv", index=False)
    sql_layer.run(con, "low_month_share_2013_2015").round(4).to_csv(R / "sql_low_month_share_2013_2015.csv", index=False)
    con.close()


def stage_context() -> None:
    """Descriptive context from the other public tables (no modelling)."""
    arr, tv = data.load_arrivals()["Total"], data.load_visitor_days()
    los, hotel, rec = data.load_length_of_stay(), data.load_hotel(), data.load_receipts_quarterly()
    last12 = slice(arr.index[-12], arr.index[-1])
    q_last4 = rec["Tourism Receipts"].dropna().iloc[-4:]
    vd_q = tv.resample("QS").sum()
    g = lambda s: (np.log(s) - np.log(s.shift(12))).loc["2009":"2019"]
    w = los["Total International Visitor Arrivals"]
    out = {
        "last12_window": [arr.index[-12].strftime("%Y-%m"), arr.index[-1].strftime("%Y-%m")],
        "arrivals_2019": float(arr.loc["2019"].sum()), "arrivals_last12": float(arr.loc[last12].sum()),
        "visitor_days_2019": float(tv.loc["2019"].sum()), "visitor_days_last12": float(tv.loc[last12].sum()),
        "avg_los_2019": float((los["Average Length Of Stay"] * w).loc["2019"].sum() / w.loc["2019"].sum()),
        "avg_los_last12": float((los["Average Length Of Stay"] * w).loc[last12].sum() / w.loc[last12].sum()),
        "hotel_occupancy_2019": float(hotel.loc["2019", "Average Hotel Occupancy Rate"].mean()),
        "hotel_occupancy_last12": float(hotel.loc[last12, "Average Hotel Occupancy Rate"].mean()),
        "avg_room_rate_2019": float(hotel.loc["2019", "Average Room Rate"].mean()),
        "avg_room_rate_last12": float(hotel.loc[last12, "Average Room Rate"].mean()),
        "receipts_2019_sgd_m": float(rec.loc["2019", "Tourism Receipts"].sum()),
        "receipts_last4q_sgd_m": float(q_last4.sum()),
        "receipts_last4q_window": [q_last4.index[0].strftime("%Y-%m"), (q_last4.index[-1] + pd.DateOffset(months=2)).strftime("%Y-%m")],
        "receipts_per_visitor_day_2019_sgd": float(rec.loc["2019", "Tourism Receipts"].sum() * 1e6 / tv.loc["2019"].sum()),
        "receipts_per_visitor_day_last4q_sgd": float(q_last4.sum() * 1e6 / vd_q.reindex(q_last4.index).sum()),
        "corr_yoy_visitor_days_vs_gross_lettings_2009_2019": float(np.corrcoef(g(tv), g(hotel["Gross Lettings"]))[0, 1]),
        "corr_yoy_arrivals_vs_gross_lettings_2009_2019": float(np.corrcoef(g(arr), g(hotel["Gross Lettings"]))[0, 1]),
    }
    pipeline.write_json("context.json", out)


def stage_monitor(champion: str) -> None:
    """Replay both monitors month by month over 2015-2026 for the champion's 1-month forecasts."""
    Y, covars, ev = _ev()
    ref_end = E.ts(config.PRE_EVAL_START)
    brk = E.ts(config.COVID_START)
    h1 = ev[(ev["model"] == champion) & (ev["h"] == 1)]
    perf = monitor.performance_monitor(monitor.monthly_metric(h1[h1["strategy"] == "asis"]), ref_end)
    m_mask = monitor.monthly_metric(E.combined_strategy(h1, "mask"))
    perf_mask = monitor.performance_monitor(m_mask, ref_end)
    post = perf_mask.loc[E.ts(config.POST_EVAL_START) + pd.DateOffset(months=monitor.PERF_WINDOW):]
    d1 = features.build_design(Y, covars)
    d1 = d1[d1["h"] == 1]
    dd = monitor.data_drift_monitor(d1, ref_end)
    # the deployed artifact and `sva.cli monitor` build the inputs with the COVID months masked;
    # before the break the two replays are the same
    dm = features.build_design(features.apply_mask(Y, True), covars)
    dd_mask = monitor.data_drift_monitor(dm[dm["h"] == 1], ref_end).loc[E.ts(config.COVID_END):]
    out = perf.add_prefix("perf_").join(dd.add_prefix("data_"), how="left")
    out.index = out.index.strftime("%Y-%m")
    out.round(5).rename_axis("month").to_csv(R / "monitor_backtest.csv")
    pm = perf_mask.copy()
    pm.index = pm.index.strftime("%Y-%m")
    pm.round(5).rename_axis("month").to_csv(R / "monitor_backtest_mask_policy.csv")
    first_month = perf.index[perf.index > ref_end][0]
    summ = {
        "model": champion, "reference_end": config.PRE_EVAL_START, "break_month": config.COVID_START,
        "first_month_checked": first_month.strftime("%Y-%m"),
        "perf_threshold": round(float(perf["threshold"].iloc[0]), 5),
        "perf_reference_mean": round(float(perf.loc[:ref_end, "metric"].mean()), 5),
        "perf_metric_break_month": round(float(perf.loc[brk, "metric"]), 5),
        "performance_asis": monitor.alarm_summary(perf.loc[first_month:, "alarm"], brk),
        "performance_mask_policy_post": {
            "first_month_checked": post.index[0].strftime("%Y-%m"), "months_checked": int(len(post)),
            "alarm_months": [d.strftime("%Y-%m") for d in post[post["alarm"]].index]},
        "data_drift": monitor.alarm_summary(dd["alarm"], brk),
        "data_tail_max_before_break": round(float(dd.loc[: brk - pd.DateOffset(months=1), "tail_max"].max()), 2),
        "data_tail_break_month": round(float(dd.loc[brk, "tail_max"]), 2),
        "data_drift_recovery_alarms": [d.strftime("%Y-%m") for d in dd.loc[E.ts(config.COVID_END):][dd.loc[E.ts(config.COVID_END):, "alarm"]].index],
        "data_drift_recovery_alarms_mask_policy": [d.strftime("%Y-%m") for d in dd_mask[dd_mask["alarm"]].index],
        "data_drift_alarms_from": {y: int(dd.loc[str(y), "alarm"].sum()) for y in sorted(set(dd.index.year)) if y >= 2020},
        "psi_fixed_reference": monitor.alarm_summary(dd["psi_alarm"], brk),
        "psi_median_before_break": round(float(dd.loc[: brk - pd.DateOffset(months=1), "psi_max"].median()), 4),
        "psi_alarm": monitor.PSI_ALARM, "perf_window": monitor.PERF_WINDOW, "perf_sigma": monitor.PERF_SIGMA,
        "tail_alarm_pct": monitor.TAIL_ALARM, "tail_band_pct": round(100 * (1 - 2 * monitor.TAIL_Q), 1), "ref_months": monitor.REF_MONTHS,
        "data_window": monitor.DATA_WINDOW, "drift_features": monitor.DRIFT_FEATURES,
    }
    pipeline.write_json("monitor_summary.json", summ)


def stage_serve(champion: str, demo_cutoff: str = "2025-09") -> None:
    """Persist the production artifact, score it, and run a frozen-model demo: train once at
    demo_cutoff, score the following months without retraining, compare with monthly retraining."""
    Y, covars, ev = _ev()
    evm = E.combined_strategy(ev, "mask")
    art = serve.retrain(champion, None, "mask", evm=evm)
    fc = serve.score(art)
    fc.to_csv(R / "forecast_latest.csv", index=False)
    pipeline.write_json("monitor_status.json", serve.monitor_status(art))
    demo = serve.retrain(champion, demo_cutoff, "mask", out_dir=config.MODELS / f"demo_frozen_{demo_cutoff.replace('-', '')}", evm=evm)
    st = serve.monitor_status(demo)
    frozen = pd.Series(st["performance"]["metric_by_month"])
    re = ev[(ev["model"] == champion) & (ev["h"] == 1) & (ev["strategy"] == "mask")]
    retr = monitor.monthly_metric(re)
    retr.index = retr.index.strftime("%Y-%m")
    retr = retr.reindex(frozen.index)
    st["frozen_vs_monthly_retrain"] = {
        "months": list(frozen.index), "frozen_mean_abs_log_err": round(float(frozen.mean()), 5),
        "retrained_mean_abs_log_err": round(float(retr.mean()), 5),
        "months_frozen_better": int((frozen < retr).sum()), "n_months": int(len(frozen))}
    pipeline.write_json("monitor_status_frozen_demo.json", st)
    meta = json.loads((art / "meta.json").read_text())
    pipeline.write_json("production_artifact.json", {
        "artifact": art.name, "model": meta["model"], "cutoff": meta["cutoff"], "strategy": meta["strategy"],
        "n_train_rows": meta.get("n_train_rows"), "last_train_target": meta.get("last_train_target"),
        "features": meta.get("features"), "versions": meta["versions"],
        "data_fingerprint": meta["data_fingerprint"], "demo_artifact": demo.name})
