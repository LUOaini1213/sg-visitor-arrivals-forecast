"""The operational CLI end to end on the committed snapshot: retrain into a temporary
directory, score without refitting, monitor with the documented exit codes."""
import json

import pandas as pd

from sva import cli, config


def test_cli_retrain_score_monitor(tmp_path, capsys):
    art = tmp_path / "lgbm_full_202606"
    assert cli.main(["retrain", "--model", "lgbm_full", "--cutoff", "2026-06",
                     "--out-dir", str(art)]) == 0
    meta = json.loads((art / "meta.json").read_text())
    assert meta["cutoff"] == "2026-06" and meta["last_train_target"] <= "2026-06"
    assert (art / "model.txt").exists()

    out = tmp_path / "fc.csv"
    assert cli.main(["score", "--artifact", str(art), "--origin", "2026-06", "--out", str(out)]) == 0
    fc = pd.read_csv(out)
    assert len(fc) == 16 * 12 and fc["forecast"].gt(0).all()
    assert fc["target_month"].min() == "2026-07"

    # scoring must not refit: the booster file is unchanged
    before = (art / "model.txt").read_bytes()
    cli.main(["score", "--artifact", str(art), "--out", str(tmp_path / "fc2.csv")])
    assert (art / "model.txt").read_bytes() == before

    code = cli.main(["monitor", "--artifact", str(art), "--out", str(tmp_path / "st.json")])
    st = json.loads((tmp_path / "st.json").read_text())
    alarm = st["data_drift"]["alarm"] or bool(st["performance"].get("alarm_months"))
    assert code == (2 if alarm else 0)


def test_score_refuses_origin_before_cutoff():
    import pytest
    with pytest.raises(ValueError):
        cli.main(["score", "--artifact", str(config.MODELS / "lgbm_full_202609"), "--origin", "2025-01"])


def test_committed_forecast_reproduces_from_committed_artifact():
    from sva import serve
    fc = serve.score(config.MODELS / "lgbm_full_202609")
    ref = pd.read_csv(config.RESULTS / "forecast_latest.csv")
    pd.testing.assert_series_equal(fc["forecast"].reset_index(drop=True), ref["forecast"], check_dtype=False,
                                  check_exact=False, rtol=1e-6)
