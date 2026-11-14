"""No future data in features or forecasts.

Method: take a panel, replace EVERY value dated after a cut month with garbage, and require
that everything computed for origins at or before the cut is bit-for-bit unchanged. A feature
or training filter that reads the future cannot pass this.
"""
import numpy as np
import pandas as pd
import pytest

from sva import backtest, evaluation, features, models

CUT = pd.Timestamp("2018-06-01")


def scramble_after(Y: pd.DataFrame, cut: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = Y.copy()
    after = out.index > cut
    out.loc[after] = rng.uniform(1, 1e7, size=(after.sum(), Y.shape[1])).round()
    return out


def fake_covars(Y: pd.DataFrame, seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    fx = pd.DataFrame({"Renminbi": np.exp(rng.normal(0, 0.05, len(Y)).cumsum())}, index=Y.index)
    ch = pd.DataFrame({"Aircraft Arrivals": rng.uniform(9e3, 1.5e4, len(Y)),
                       "Passengers Arriving": rng.uniform(1e6, 3e6, len(Y))}, index=Y.index)
    return fx, ch


@pytest.fixture(scope="module")
def Y(clean_panel):
    return clean_panel.rename(columns={"S0": "China"}).iloc[:, :3]


def test_feature_rows_do_not_change_when_the_future_changes(Y):
    fx, ch = fake_covars(Y)
    a = features.build_design(Y, features.covariate_frame(Y.index, list(Y.columns), fx, ch))
    Y2 = scramble_after(Y, CUT)
    fx2, ch2 = scramble_after(fx, CUT, 5), scramble_after(ch, CUT, 6)
    b = features.build_design(Y2, features.covariate_frame(Y.index, list(Y.columns), fx2, ch2))
    cols = features.FEATURE_SETS["lgbm_full"] + ["base"]
    past_a = a[a["origin"] <= CUT].reset_index(drop=True)
    past_b = b[b["origin"] <= CUT].reset_index(drop=True)
    assert len(past_a) > 1000
    pd.testing.assert_frame_equal(past_a[cols], past_b[cols], check_exact=True)
    # targets already observed at the cut are unchanged too; later ones did change
    seen = past_a["target_month"] <= CUT
    assert (past_a.loc[seen, "target"] == past_b.loc[seen, "target"]).all()
    assert (past_a.loc[~seen, "target"] != past_b.loc[~seen, "target"]).all()
    # and the scramble really reached the later rows (the test is not vacuous)
    assert not np.allclose(a.loc[a["origin"] > CUT, "dev0"], b.loc[b["origin"] > CUT, "dev0"])


def test_covariates_at_an_origin_use_only_values_up_to_it(Y):
    fx, ch = fake_covars(Y)
    c1 = features.covariate_frame(Y.index, list(Y.columns), fx, ch)
    c2 = features.covariate_frame(Y.index, list(Y.columns), scramble_after(fx, CUT, 5), scramble_after(ch, CUT, 6))
    for k in c1:
        pd.testing.assert_frame_equal(c1[k].loc[:CUT], c2[k].loc[:CUT], check_exact=True)
    assert c1["fx_yoy"]["China"].notna().sum() > 100
    assert c1["fx_yoy"]["S1"].isna().all()          # no currency mapped -> missing, not zero


@pytest.mark.parametrize("strategy", ["asis", "mask"])
def test_forecasts_at_an_origin_do_not_change_when_the_future_changes(Y, strategy):
    fx, ch = fake_covars(Y)
    cov = features.covariate_frame(Y.index, list(Y.columns), fx, ch)
    Y2 = scramble_after(Y, CUT)
    cov2 = features.covariate_frame(Y.index, list(Y.columns), scramble_after(fx, CUT, 5), scramble_after(ch, CUT, 6))
    origins = [CUT - pd.DateOffset(months=7), CUT]
    a = backtest.run_backtest(Y, cov, origins, strategy)
    b = backtest.run_backtest(Y2, cov2, origins, strategy)
    assert set(a["model"]) == set(backtest.ALL_MODELS)
    assert len(a) == len(backtest.ALL_MODELS) * 3 * 12 * 2
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_forecast_from_truncated_history_equals_forecast_from_full_history(Y):
    """Physically deleting the future must give the same answer as having it in memory."""
    fx, ch = fake_covars(Y)
    cov = features.covariate_frame(Y.index, list(Y.columns), fx, ch)
    full = backtest.run_backtest(Y, cov, [CUT], "asis", backtest.NAIVE_MODELS + backtest.LGBM_MODELS)
    Yt = Y.loc[:CUT]
    cov_t = features.covariate_frame(Yt.index, list(Y.columns), fx.loc[:CUT], ch.loc[:CUT])
    trunc = backtest.run_backtest(Yt, cov_t, [CUT], "asis", backtest.NAIVE_MODELS + backtest.LGBM_MODELS)
    pd.testing.assert_frame_equal(full, trunc, check_exact=True)


def test_lgbm_training_rows_never_have_a_target_after_the_origin(Y, monkeypatch):
    seen = []
    real = models.fit_lgbm

    def spy(train, feats):
        seen.append((train["target_month"].max(), train["origin"].max(), len(train)))
        return real(train, feats)

    monkeypatch.setattr(models, "fit_lgbm", spy)
    d = features.build_design(Y)
    backtest.lgbm_forecasts(d, [CUT], ["lgbm_lags"])
    assert len(seen) == 1
    max_target, max_origin, n = seen[0]
    assert max_target == CUT                    # uses everything it may ...
    assert max_origin == CUT - pd.DateOffset(months=1)   # ... and the newest usable origin is one month back
    assert n > 500


def test_interval_radius_uses_only_errors_published_at_the_origin():
    origins = pd.date_range("2015-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(0)
    ev = pd.DataFrame({"model": "m", "series": "s", "h": 3, "origin": origins,
                       "target_month": origins + pd.DateOffset(months=3),
                       "err_log": rng.normal(0, 0.1, 60), "se_log": np.nan})
    a = evaluation.add_conformal(ev)
    i = 40
    T = origins[i]
    ev2 = ev.copy()
    ev2.loc[ev2["target_month"] > T, "err_log"] = 99.0      # errors not yet observable at T
    b = evaluation.add_conformal(ev2)
    for c in ["r80_exp", "r95_exp", "r80_roll", "r95_roll", "n_calib"]:
        assert a.loc[i, c] == b.loc[i, c]
    # origin 40 at h = 3 can see the errors of origins 0..37
    assert a.loc[i, "n_calib"] == 38
    assert a.loc[i, "r80_exp"] == pytest.approx(
        np.sort(np.abs(ev["err_log"].values[:38]))[int(np.ceil(39 * 0.8)) - 1])
    assert a.loc[i, "r80_roll"] == pytest.approx(
        np.sort(np.abs(ev["err_log"].values[14:38]))[int(np.ceil(25 * 0.8)) - 1])
    # too little history -> no interval rather than a made-up one
    assert a.loc[20, "n_calib"] == 18 and np.isnan(a.loc[20, "r80_exp"])
