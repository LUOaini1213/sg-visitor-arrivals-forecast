"""The committed documents must be exactly what results/ renders to, and a few headline numbers
are re-derived here from the raw result files, not from sva/report.py."""
import json

import pandas as pd
import pytest

from sva import config, report

R = config.RESULTS


@pytest.fixture(scope="module")
def H():
    return report.build_headline()


@pytest.mark.parametrize("src,dst", list(report.TEMPLATES.items()))
def test_committed_document_equals_render(H, src, dst):
    text = (config.ROOT / src).read_text(encoding="utf-8")
    committed = (config.ROOT / dst).read_text(encoding="utf-8")
    assert committed == report.render(text, H), f"{dst} is stale: run `python run_all.py --readme-only`"


def test_no_unfilled_placeholders():
    for dst in report.TEMPLATES.values():
        assert "{{" not in (config.ROOT / dst).read_text(encoding="utf-8")


def test_champion_mase_rederived(H):
    ov = pd.read_csv(R / "accuracy_overall.csv")
    post = ov[(ov["window"] == "post") & (ov["strategy"] == "mask")]
    best = post.loc[post["mase_all"].idxmin()]
    comp = json.loads((R / "comparisons.json").read_text())
    assert best["model"] == comp["champion"]
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    assert f"MASE {best['mase_all']:.2f})" in readme


def test_forecast_sum_rederived():
    fc = pd.read_csv(R / "forecast_latest.csv")
    t = fc[fc["series"] == "Total"]
    assert len(t) == 12
    assert (t["lo80"] <= t["forecast"]).all() and (t["forecast"] <= t["hi80"]).all()
    assert (t["lo95"] <= t["lo80"]).all() and (t["hi80"] <= t["hi95"]).all()
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{t['forecast'].sum():,.0f} arrivals" in readme


def test_recovery_total_rederived_from_raw():
    from sva import data
    arr = data.load_arrivals()["Total"]
    pct = arr.iloc[-12:].sum() / arr.loc["2019"].sum() * 100
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    assert f"total arrivals at\n{pct:.1f}%" in readme or f"total arrivals at {pct:.1f}%" in readme


def test_mutation_record_present_and_all_killed(H):
    mu = json.loads((R / "mutation_report.json").read_text())
    assert mu["total"] >= 5 and mu["caught"] == mu["total"]
    assert any(m.get("leak") for m in mu["mutants"])
    assert mu["restored_clean"] is True
