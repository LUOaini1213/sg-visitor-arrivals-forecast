"""The committed documents must be exactly what results/ renders to. The accuracy tables, the
selected model and the ML-minus-baseline intervals are recomputed here from the committed
backtest forecasts and the raw arrivals; other result files are only checked for rendering."""
import json

import pandas as pd
import pytest

from sva import backtest, config, evaluation as E, pipeline, report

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


@pytest.fixture(scope="module")
def scored():
    Y, _ = pipeline.load_inputs()
    ev = backtest.attach_actuals(pipeline.load_forecasts(), Y)
    cells = {(w, st): ev[(ev["strategy"] == st) & E.window_mask(ev, w)]
             for w, st in (("pre", "asis"), ("post", "asis"), ("post", "mask"))}
    return E.mase_scales(Y), cells


def test_accuracy_tables_recomputed_from_committed_forecasts(scored):
    scales, cells = scored
    by_h, ov = pd.read_csv(R / "accuracy_by_horizon.csv"), pd.read_csv(R / "accuracy_overall.csv")
    for (w, st), e in cells.items():
        acc = E.accuracy_table(e, scales)
        for new, ref, key in ((acc, by_h, ["model", "h"]), (E.overall(acc), ov, ["model"])):
            ref = ref[(ref["window"] == w) & (ref["strategy"] == st)].set_index(key).sort_index()
            new = new.set_index(key).sort_index()
            assert len(new) == len(ref) > 0
            pd.testing.assert_frame_equal(new, ref[new.columns], check_dtype=False, check_exact=False,
                                          rtol=0, atol=1e-4)


def test_model_comparison_recomputed_from_committed_forecasts(scored):
    scales, cells = scored
    comp = json.loads((R / "comparisons.json").read_text())
    for key, cell in (("pre", ("pre", "asis")), ("post_mask", ("post", "mask"))):
        c = comp[key]
        for name, kw in (("bootstrap_ml_minus_baseline", {}),
                         ("bootstrap_mase_ml_minus_baseline", {"scales": scales})):
            assert E.paired_block_bootstrap(cells[cell], c["best_ml"], c["best_baseline"],
                                            **kw) == pytest.approx(c[name], abs=1e-6)
    sens = pd.read_csv(R / "selection_sensitivity.csv").set_index("first_origin")
    new = E.selection_sensitivity(cells[("post", "mask")], scales)
    pd.testing.assert_frame_equal(new, sens[new.columns], check_exact=False, rtol=0, atol=1e-4,
                                  check_names=False)
    assert sens.iloc[0].idxmin() == comp["champion"]


def test_stated_test_count_is_the_collected_one(request):
    items = request.session.items
    if {i.path.name for i in items} != {p.name for p in (config.ROOT / "tests").glob("test_*.py")}:
        pytest.skip("only part of the suite was collected")
    assert len(items) == json.loads((R / "mutation_report.json").read_text())["n_tests_baseline"]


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
