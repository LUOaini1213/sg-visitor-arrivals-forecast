"""Three figures for the README, drawn from results/ files only."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, data  # noqa: E402
from .report import MODEL_LABEL  # noqa: E402

R = config.RESULTS


def _span(ax):
    ax.axvspan(pd.Timestamp(config.COVID_START + "-01"), pd.Timestamp(config.COVID_END + "-01"),
               color="0.88", zorder=0, label="masked months")


def fig_forecast():
    y = data.load_arrivals()["Total"] / 1e6
    fc = pd.read_csv(R / "forecast_latest.csv")
    t = fc[fc["series"] == "Total"]
    x = pd.to_datetime(t["target_month"] + "-01")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    _span(ax)
    ax.plot(y.loc["2015":], color="0.2", lw=1.2, label="published arrivals")
    ax.fill_between(x, t["lo95"] / 1e6, t["hi95"] / 1e6, color="#9ecae1", label="95% interval")
    ax.fill_between(x, t["lo80"] / 1e6, t["hi80"] / 1e6, color="#4292c6", label="80% interval")
    ax.plot(x, t["forecast"] / 1e6, color="#08306b", lw=1.4, label="forecast")
    ax.set_ylabel("visitor arrivals per month (million)")
    ax.set_title("Total international visitor arrivals: history and 12-month forecast")
    ax.legend(fontsize=8, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "fig_forecast_total.png", dpi=130)
    plt.close(fig)


def fig_accuracy():
    b = pd.read_csv(R / "accuracy_by_horizon.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, (w, st, title) in zip(axes, [("pre", "asis", "pre-COVID origins"),
                                         ("post", "mask", "post-reopening origins (COVID months masked)")]):
        g = b[(b["window"] == w) & (b["strategy"] == st)]
        for m in ["snaive", "level_seasonal", "sarima", "ets", "lgbm_full"]:
            gm = g[g["model"] == m]
            ax.plot(gm["h"], gm["mape_markets"], marker="o", ms=3, lw=1.2, label=MODEL_LABEL[m])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("horizon (months)")
        ax.set_ylabel("mean MAPE over 15 markets (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "fig_accuracy_by_horizon.png", dpi=130)
    plt.close(fig)


def fig_monitor():
    m = pd.read_csv(R / "monitor_backtest.csv")
    m["month"] = pd.to_datetime(m["month"] + "-01")
    m = m[m["month"] >= "2015-01-01"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    ax = axes[0]
    _span(ax)
    ax.plot(m["month"], m["perf_roll"], color="0.2", lw=1.1, label="3-month mean |log error|, h=1 (as-is pipeline)")
    ax.axhline(m["perf_threshold"].iloc[0], color="#cb181d", lw=1, ls="--", label="alarm threshold")
    ax.set_yscale("log")
    ax.set_ylabel("performance drift")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    _span(ax)
    ax.plot(m["month"], m["data_tail_max"], color="0.2", lw=1.1, label="% of series with an input outside the trailing 99% band")
    ax.axhline(25, color="#cb181d", lw=1, ls="--", label="alarm threshold")
    ax.set_ylabel("data drift (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(R / "fig_monitor_backtest.png", dpi=130)
    plt.close(fig)


def make_all():
    fig_forecast()
    fig_accuracy()
    fig_monitor()
