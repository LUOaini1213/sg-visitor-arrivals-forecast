"""Turn results/ into results/headline.json, the README, the model card and the stakeholder
brief. Templates use {{key}} placeholders; nothing here computes a model result."""
from __future__ import annotations

import json
import re

import pandas as pd

from . import config

R = config.RESULTS
TEMPLATES = {"README.template.md": "README.md",
             "DATA_SOURCES.template.md": "DATA_SOURCES.md",
             "docs/MODEL_CARD.template.md": "docs/MODEL_CARD.md",
             "brief/BRIEF.template.md": "brief/BRIEF.md"}
MODEL_LABEL = {
    "snaive": "seasonal naive", "snaive_drift": "seasonal naive x recent YoY",
    "level_seasonal": "recent level x seasonal index", "ets": "ETS (damped trend, seasonal)",
    "sarima": "SARIMA(0,1,1)(0,1,1)12", "lgbm_lags": "LightGBM, lags only",
    "lgbm_hol": "LightGBM + holidays", "lgbm_full": "LightGBM + holidays + FX/air",
}
ORDER = list(MODEL_LABEL)
MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _j(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def f1(x) -> str:
    return f"{x:.1f}"


def f2(x) -> str:
    return f"{x:.2f}"


def n0(x) -> str:
    return f"{x:,.0f}"


def months(ms) -> str:
    return ", ".join(MONTH[m - 1] for m in ms)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def accuracy_md(by_h: pd.DataFrame, ov: pd.DataFrame, window: str, strategy: str) -> str:
    b = by_h[(by_h["window"] == window) & (by_h["strategy"] == strategy)]
    o = ov[(ov["window"] == window) & (ov["strategy"] == strategy)].set_index("model")
    rows = []
    for m in ORDER:
        bm = b[b["model"] == m].set_index("h")
        rows.append([MODEL_LABEL[m]]
                    + [f1(bm.loc[h, "mape_total"]) for h in config.REPORT_HORIZONS]
                    + [f1(bm.loc[h, "mape_markets"]) for h in config.REPORT_HORIZONS]
                    + [f2(o.loc[m, "mase_all"])])
    head = (["model"] + [f"Total h={h}" for h in config.REPORT_HORIZONS]
            + [f"markets h={h}" for h in config.REPORT_HORIZONS] + ["MASE (all, h 1-12)"])
    return md_table(head, rows)


def coverage_md(cov: pd.DataFrame, policy: str, window: str, models: list[str]) -> str:
    c = cov[(cov["policy"] == policy) & (cov["window"] == window)]
    rows = []
    for m in models:
        for scheme, lab in (("exp", "conformal, all past errors"), ("roll", "conformal, last 24 errors"),
                            ("native", "model-based (Gaussian)")):
            g = c[(c["model"] == m) & (c["scheme"] == scheme)].set_index("level")
            if g.empty:
                continue
            rows.append([MODEL_LABEL[m], lab, f1(g.loc[80, "coverage"]), f1(g.loc[95, "coverage"]),
                         "+/-" + f1(g.loc[80, "median_halfwidth_pct"]) + "%"])
    return md_table(["model", "interval", "80% nominal", "95% nominal", "median 80% half-width"], rows)


def build_headline() -> dict:
    H: dict[str, str] = {}
    meta, comp = _j("backtest_meta.json"), _j("comparisons.json")
    by_h, ov = pd.read_csv(R / "accuracy_by_horizon.csv"), pd.read_csv(R / "accuracy_overall.csv")
    cov = pd.read_csv(R / "interval_coverage.csv")
    seg, ctx, mon = _j("segmentation_summary.json"), _j("context.json"), _j("monitor_summary.json")
    demo, prod = _j("monitor_status_frozen_demo.json"), _j("production_artifact.json")
    prov = json.loads((config.RAW / "provenance.json").read_text())["files"]
    champ = comp["champion"]

    H["first_month"], H["last_month"] = meta["first_month"], meta["last_month"]
    H["n_series"] = str(len(meta["series"]))
    H["n_markets"] = str(len(meta["series"]) - 1)
    H["markets_list"] = ", ".join(meta["series"][1:])
    H["n_forecasts"] = n0(meta["n_rows"])
    H["n_failed_fits"] = str(meta["n_failed_fits"])
    H["n_datasets"] = str(len(prov))
    H["covid_start"], H["covid_end"] = config.COVID_START, config.COVID_END
    H["first_origin"], H["pre_eval_start"] = config.FIRST_ORIGIN, config.PRE_EVAL_START
    H["pre_last_target"], H["post_eval_start"] = config.PRE_LAST_TARGET, config.POST_EVAL_START
    H["last_origin"] = meta["asis_origins"][1]
    for w, st, tag in (("pre", "asis", "pre"), ("post", "asis", "post_asis"), ("post", "mask", "post_mask")):
        H[f"table_{tag}"] = accuracy_md(by_h, ov, w, st)
        b = by_h[(by_h["window"] == w) & (by_h["strategy"] == st)]
        H[f"n_origins_{tag}_h1"] = str(int(b[b["h"] == 1]["n_origins"].iloc[0]))
        H[f"n_origins_{tag}_h12"] = str(int(b[b["h"] == 12]["n_origins"].iloc[0]))
        o = ov[(ov["window"] == w) & (ov["strategy"] == st)].set_index("model")
        for m in ORDER:
            H[f"{tag}_{m}_mase"] = f2(o.loc[m, "mase_all"])
            H[f"{tag}_{m}_mape_total"] = f1(o.loc[m, "mape_total"])
            H[f"{tag}_{m}_mape_markets"] = f1(o.loc[m, "mape_markets"])
    for key in ("pre", "post_mask"):
        c = comp[key]
        H[f"{key}_best_baseline"] = MODEL_LABEL[c["best_baseline"]]
        H[f"{key}_best_ml"] = MODEL_LABEL[c["best_ml"]]
        H[f"{key}_best_baseline_mase"] = H[f"{key}_{c['best_baseline']}_mase"]
        H[f"{key}_best_ml_mase"] = H[f"{key}_{c['best_ml']}_mase"]
        bs = c["bootstrap_ml_minus_baseline"]
        H[f"{key}_boot_diff"] = f"{bs['mean_diff_pp']:+.2f}"
        H[f"{key}_boot_lo"], H[f"{key}_boot_hi"] = f"{bs['ci95_lo']:+.2f}", f"{bs['ci95_hi']:+.2f}"
        H[f"{key}_boot_verdict"] = ("the interval excludes zero" if bs["ci95_lo"] * bs["ci95_hi"] > 0
                                    else "the interval includes zero")
        H[f"{key}_win_best_ml"] = f1(c["win_rate_vs_snaive_pct"][c["best_ml"]])
        H[f"{key}_win_best_baseline"] = f1(c["win_rate_vs_snaive_pct"][c["best_baseline"]])
        bm = c["bootstrap_mase_ml_minus_baseline"]
        H[f"{key}_mase_diff"] = f"{bm['mean_diff_mase']:+.3f}"
        H[f"{key}_mase_lo"], H[f"{key}_mase_hi"] = f"{bm['ci95_lo']:+.3f}", f"{bm['ci95_hi']:+.3f}"
        H[f"{key}_mase_verdict"] = ("the interval excludes zero" if bm["ci95_lo"] * bm["ci95_hi"] > 0
                                    else "the interval includes zero")
    H["champion"], H["champion_id"] = MODEL_LABEL[champ], champ
    sens = pd.read_csv(R / "selection_sensitivity.csv").set_index("first_origin")
    order = [m for m in ORDER if m in ("snaive", "level_seasonal", "ets", "sarima") or m.startswith("lgbm")]
    H["table_sensitivity"] = md_table(
        ["origins from"] + [MODEL_LABEL[m] for m in order] + ["lowest MASE"],
        [[o] + [f2(r[m]) for m in order] + [MODEL_LABEL[r.idxmin()]] for o, r in sens.iterrows()])
    H["sens_n"], H["sens_n_champion"] = str(len(sens)), str(int((sens.idxmin(axis=1) == champ).sum()))
    H["sens_last_origin"] = str(sens.index[-1])
    H["sens_last_best"] = MODEL_LABEL[sens.iloc[-1].idxmin()]
    H["sens_last_best_mase"], H["sens_last_champ_mase"] = f2(sens.iloc[-1].min()), f2(sens.iloc[-1][champ])
    H["post_asis_champ_mase"], H["post_mask_champ_mase"] = H[f"post_asis_{champ}_mase"], H[f"post_mask_{champ}_mase"]
    H["post_mask_champ_mape_total"], H["post_mask_champ_mape_markets"] = H[f"post_mask_{champ}_mape_total"], H[f"post_mask_{champ}_mape_markets"]
    yr = pd.read_csv(R / "accuracy_post_by_target_year.csv").set_index("model")
    H["table_post_by_year"] = md_table(["model"] + list(yr.columns),
                                       [[MODEL_LABEL[m]] + [f1(v) for v in yr.loc[m]] for m in ORDER])
    H["post_first_year"], H["post_last_year"] = yr.columns[0], yr.columns[-1]
    H["snaive_first_year"], H["snaive_last_year"] = f1(yr.loc["snaive"].iloc[0]), f1(yr.loc["snaive"].iloc[-1])
    H["level_last_year"] = f1(yr.loc["level_seasonal"].iloc[-1])
    H["champ_first_year"], H["champ_last_year"] = f1(yr.loc[champ].iloc[0]), f1(yr.loc[champ].iloc[-1])
    show = ["snaive", "sarima", "level_seasonal", champ]
    H["table_cov_pre"] = coverage_md(cov, "mask", "pre", show)
    H["table_cov_post"] = coverage_md(cov, "mask", "post", show)
    def cv(policy, window, model, scheme, level, col="coverage"):
        g = cov[(cov["policy"] == policy) & (cov["window"] == window) & (cov["model"] == model)
                & (cov["scheme"] == scheme) & (cov["level"] == level)]
        return float(g[col].iloc[0])
    for w in ("pre", "post"):
        for lv in (80, 95):
            H[f"cov_{w}_champ_roll_{lv}"] = f1(cv("mask", w, champ, "roll", lv))
            H[f"cov_{w}_sarima_native_{lv}"] = f1(cv("mask", w, "sarima", "native", lv))
    H["cov_pre_n"] = n0(cv("mask", "pre", champ, "roll", 80, "n"))
    H["cov_post_n"] = n0(cv("mask", "post", champ, "roll", 80, "n"))
    H["asis_post_champ_halfwidth80"] = n0(cv("asis", "post", champ, "roll", 80, "median_halfwidth_pct"))
    H["mask_post_champ_halfwidth80"] = f1(cv("mask", "post", champ, "roll", 80, "median_halfwidth_pct"))
    H["sarima_native_post_halfwidth80"] = f1(cv("mask", "post", "sarima", "native", 80, "median_halfwidth_pct"))
    cy = pd.read_csv(R / "coverage_champion_by_target_year.csv")
    H["table_cov_by_year"] = md_table(["target year", "forecasts", "80% nominal", "95% nominal"],
                                      [[str(int(r.target_year)), n0(r.n), f1(r.cov80_roll), f1(r.cov95_roll)]
                                       for r in cy.itertuples()])
    H["cov80_first_year"], H["cov80_last_year"] = f1(cy["cov80_roll"].iloc[0]), f1(cy["cov80_roll"].iloc[-1])

    # segmentation
    H["seg_n_markets"], H["seg_k"] = str(seg["n_markets"]), str(seg["k"])
    H["seg_min_arrivals"] = n0(seg["min_2019_arrivals"])
    H["seg_silhouette"] = f2(seg["silhouette_by_k"][str(seg["k"])])
    H["seg_ari_min"], H["seg_ari_max"] = f2(min(seg["leave_one_year_out_ari"])), f2(max(seg["leave_one_year_out_ari"]))
    H["table_clusters"] = md_table(
        ["cluster", "markets", "peak months", "trough months", "median recovery vs 2019"],
        [[k, ", ".join(c["markets"]), months(c["peak_months"]), months(c["trough_months"]),
          f1(c["median_recovery_pct"]) + "%"] for k, c in seg["clusters"].items()])
    H["recovery_total"] = f1(seg["recovery_total_pct"])
    H["recovery_window"] = " to ".join(seg["recovery_window"])
    H["n_above_2019"] = str(seg["n_markets_above_2019"])
    sm = pd.read_csv(R / "segmentation_markets.csv").set_index("market")
    big = sm.sort_values("arrivals_2019", ascending=False).head(8)
    H["table_recovery_top"] = md_table(
        ["market", "2019 arrivals", "latest 12 months", "vs 2019", "first 3 months at 90% of 2019 (last month)"],
        [[m, n0(r.arrivals_2019), n0(r.arrivals_last12), f1(r.recovery_pct) + "%",
          r.first_month_at_90pct if isinstance(r.first_month_at_90pct, str) else "not yet"]
         for m, r in big.iterrows()])
    H["low_months"] = months(seg["low_months"])
    H["low_months_same_recent"] = ("the same four months" if seg["low_months"] == seg["low_months_recent_2024_2025"]
                                   else months(seg["low_months_recent_2024_2025"]))
    idx = seg["low_month_index"]
    H["low_index_min"] = f2(min(idx.values()))
    H["peak_index_max"] = f2(max(idx.values()))
    H["stb_coverage"] = f1(seg["stb_table_coverage_of_total_vd_pct"])
    meas = pd.read_csv(R / "low_month_shares_measured_2013_2015.csv").set_index("market")
    est = pd.read_csv(R / "low_month_shares_estimated_recent.csv").set_index("market")
    H["n_stb_markets"] = str(len(meas))
    top = list(meas.index[:8])
    H["table_low_months"] = md_table(
        ["market", "share of low-month visitor days 2013-15 (measured)", "share in other months",
         "over-index", "estimated share, latest 24 months", "estimated over-index"],
        [[m, f1(meas.loc[m, "share_low_pct"]) + "%", f1(meas.loc[m, "share_other_pct"]) + "%",
          f2(meas.loc[m, "over_index"]), f1(est.loc[m, "share_low_pct"]) + "%", f2(est.loc[m, "over_index"])]
         for m in top])
    top3 = list(meas.index[:3])
    H["low_top3"] = ", ".join(top3)
    H["low_top3_share"] = f1(meas.loc[top3, "share_low_pct"].sum())
    over = meas[(meas["share_low_pct"] >= 3) & (meas["over_index"] > 1.1)].sort_values("over_index", ascending=False)
    H["low_over_markets"] = ", ".join(f"{m} ({f2(r.over_index)})" for m, r in over.iterrows())
    under = meas[(meas["share_low_pct"] >= 3) & (meas["over_index"] < 0.95)].sort_values("over_index")
    H["low_under_markets"] = ", ".join(f"{m} ({f2(r.over_index)})" for m, r in under.iterrows())
    chk = seg["estimate_check"]
    H["est_ratio_mean"] = f2(chk["est_over_published_mean"])
    H["est_ratio_min"], H["est_ratio_max"] = f2(chk["est_over_published_min"]), f2(chk["est_over_published_max"])
    H["est_window"] = f"{chk['first_month']} to {chk['last_month']}"
    H["est_china_share"] = f1(est.loc["China", "share_low_pct"])
    H["est_china_index"] = f2(est.loc["China", "over_index"])

    # context
    H["arrivals_2019"], H["arrivals_last12"] = n0(ctx["arrivals_2019"]), n0(ctx["arrivals_last12"])
    H["vd_2019"], H["vd_last12"] = n0(ctx["visitor_days_2019"]), n0(ctx["visitor_days_last12"])
    H["vd_recovery"] = f1(ctx["visitor_days_last12"] / ctx["visitor_days_2019"] * 100)
    H["los_2019"], H["los_last12"] = f2(ctx["avg_los_2019"]), f2(ctx["avg_los_last12"])
    H["occ_2019"], H["occ_last12"] = f1(ctx["hotel_occupancy_2019"]), f1(ctx["hotel_occupancy_last12"])
    H["arr_2019"], H["arr_last12"] = n0(ctx["avg_room_rate_2019"]), n0(ctx["avg_room_rate_last12"])
    H["receipts_2019"], H["receipts_last4q"] = n0(ctx["receipts_2019_sgd_m"]), n0(ctx["receipts_last4q_sgd_m"])
    H["receipts_window"] = " to ".join(ctx["receipts_last4q_window"])
    H["rpvd_2019"], H["rpvd_last4q"] = n0(ctx["receipts_per_visitor_day_2019_sgd"]), n0(ctx["receipts_per_visitor_day_last4q_sgd"])
    H["corr_vd_lettings"] = f2(ctx["corr_yoy_visitor_days_vs_gross_lettings_2009_2019"])

    # monitor
    pa, dd, psi = mon["performance_asis"], mon["data_drift"], mon["psi_fixed_reference"]
    H["mon_first_checked"] = mon["first_month_checked"]
    H["mon_months_before"] = str(pa["months_checked_before_break"])
    H["mon_perf_alarms_before"] = str(pa["alarms_before_break"])
    H["mon_perf_first"] = str(pa["first_alarm_from_break"])
    H["mon_perf_threshold"] = f"{mon['perf_threshold']:.3f}"
    H["mon_perf_ref_mean"] = f"{mon['perf_reference_mean']:.3f}"
    H["mon_perf_break_metric"] = f"{mon['perf_metric_break_month']:.3f}"
    H["mon_perf_asis_last"] = str(pa["last_alarm"])
    mp = mon["performance_mask_policy_post"]
    H["mon_mask_alarm_n"], H["mon_mask_checked"] = str(len(mp["alarm_months"])), str(mp["months_checked"])
    H["mon_mask_first_checked"] = mp["first_month_checked"]
    H["mon_data_alarms_before"] = str(dd["alarms_before_break"])
    H["mon_data_first"] = str(dd["first_alarm_from_break"])
    H["mon_tail_before_max"] = f1(mon["data_tail_max_before_break"])
    H["mon_tail_break"] = f1(mon["data_tail_break_month"])
    H["mon_tail_alarm"] = f"{mon['tail_alarm_pct']:.0f}"
    H["mon_data_recovery_alarms"] = ", ".join(mon["data_drift_recovery_alarms"])
    H["mon_data_recovery_alarms_mask"] = ", ".join(mon["data_drift_recovery_alarms_mask_policy"])
    H["mon_psi_alarms_before"] = str(psi["alarms_before_break"])
    H["mon_psi_first"] = str(psi["first_alarm_from_break"])
    H["mon_psi_median_before"] = f2(mon["psi_median_before_break"])
    fr = demo["frozen_vs_monthly_retrain"]
    H["demo_cutoff"] = demo["trained_cutoff"]
    H["demo_months"] = str(fr["n_months"])
    H["demo_frozen_err"] = f"{fr['frozen_mean_abs_log_err']:.3f}"
    H["demo_retrained_err"] = f"{fr['retrained_mean_abs_log_err']:.3f}"
    H["demo_frozen_better"] = str(fr["months_frozen_better"])
    H["demo_alarms"] = str(len(demo["performance"]["alarm_months"]))
    H["demo_threshold"] = f"{demo['performance']['threshold']:.3f}"

    # production artifact + latest forecast
    H["prod_artifact"], H["prod_cutoff"] = prod["artifact"], prod["cutoff"]
    H["prod_train_rows"] = n0(prod["n_train_rows"]) if prod.get("n_train_rows") else "n/a"
    H["prod_n_features"] = str(len(prod["features"])) if prod.get("features") else "0"
    H["prod_versions"] = ", ".join(f"{k} {v}" for k, v in prod["versions"].items())
    fc = pd.read_csv(R / "forecast_latest.csv")
    t = fc[fc["series"] == "Total"]
    H["fc_first_month"], H["fc_last_month"] = t["target_month"].iloc[0], t["target_month"].iloc[-1]
    H["fc_total_12m"] = n0(t["forecast"].sum())
    H["fc_total_vs_last12"] = f"{(t['forecast'].sum() / ctx['arrivals_last12'] - 1) * 100:+.1f}"
    H["table_forecast_total"] = md_table(
        ["month", "forecast", "80% interval", "95% interval"],
        [[r.target_month, n0(r.forecast), f"{n0(r.lo80)} - {n0(r.hi80)}", f"{n0(r.lo95)} - {n0(r.hi95)}"]
         for r in t.itertuples()])
    h1 = t.iloc[0]
    H["fc_next_month"], H["fc_next"] = h1["target_month"], n0(h1["forecast"])
    H["fc_next_lo80"], H["fc_next_hi80"] = n0(h1["lo80"]), n0(h1["hi80"])
    mut_p = R / "mutation_report.json"
    if mut_p.exists():
        mu = json.loads(mut_p.read_text())
        H["mut_caught"], H["mut_total"] = str(mu["caught"]), str(mu["total"])
        H["n_tests"] = str(mu["n_tests_baseline"])
        H["table_mutants"] = md_table(
            ["fault introduced", "leak?", "caught", "first failing test"],
            [[m["what"], "yes" if m["leak"] else "no", "yes" if m["killed"] else "**no**",
              "`" + m["first_failure"].removeprefix("FAILED ").removeprefix("ERROR ").split(" - ")[0] + "`"
              if m["killed"] else "-"] for m in mu["mutants"]])
    else:
        H["mut_caught"] = H["mut_total"] = H["n_tests"] = "n/a"
        H["table_mutants"] = "(not run yet)"
    H["table_sources"] = md_table(
        ["file", "dataset", "last updated", "bytes", "SHA-256"],
        [[f"`{p['file']}`", f"[{p['name']}]({p['page_url']})", str(p["last_updated_at"])[:10],
          n0(p["bytes"]), f"`{p['sha256']}`"] for p in prov])
    return H


def render(text: str, H: dict) -> str:
    def sub(m):
        if m.group(1) not in H:
            raise KeyError(f"template placeholder without a value: {m.group(1)}")
        return H[m.group(1)]
    return re.sub(r"\{\{(\w+)\}\}", sub, text)


def write_all() -> dict:
    H = build_headline()
    (R / "headline.json").write_text(json.dumps(H, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for src, dst in TEMPLATES.items():
        text = (config.ROOT / src).read_text(encoding="utf-8")
        (config.ROOT / dst).write_text(render(text, H), encoding="utf-8", newline="\n")
    return H
