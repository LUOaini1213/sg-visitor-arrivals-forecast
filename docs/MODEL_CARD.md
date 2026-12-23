# Model card: monthly visitor-arrivals forecaster

Generated from `results/` by `run_all.py`. Personal project on public data; not affiliated with
the Singapore Tourism Board; never deployed.

## Model

- **Selected model:** LightGBM + holidays + FX/air (`lgbm_full`), artifact `models/lgbm_full_202609`,
  trained on data to 2026-09.
- **Type:** one global gradient-boosted tree model (LightGBM) over 16 series and
  horizons 1-12. It predicts the log residual of the actual over a transparent baseline (mean
  deseasonalised level of the last 3 months plus the target month's seasonal factor, estimated
  from the last 5 complete, unmasked calendar years).
- **Training rows:** 33,024; **features:** 20 (series id, horizon,
  target month, deviations of the last 2 months from the level, 3- and 12-month level change,
  seasonal factor, holiday-window shares for the target and origin months, exchange-rate change,
  Changi aircraft and passenger arrival growth).
- **Hyperparameters:** fixed in advance (`sva/models.py`, `LGBM_PARAMS`), not tuned.
- **Libraries:** python 3.11.5, numpy 1.24.3, pandas 2.0.3, lightgbm 4.7.0, statsmodels 0.14.0.
- **Fallback:** recent level x seasonal index (`level_seasonal`), which needs no training and
  performed alike (see below).

## Intended use

Monthly planning-level forecasts of international visitor arrivals to Singapore, total and for
15 source markets, 1-12 months ahead, with intervals. Not for: daily or weekly
planning, markets outside the 15, scenario analysis of policy changes, or any use
that needs an official figure.

## Data

Public monthly arrivals by place of residence, 2008-01 to 2026-09, plus public
exchange rates and Changi air traffic (see `DATA_SOURCES.md`). Final, revised figures; no
real-time vintages.

## Assumptions

1. 2020-02 to 2022-03 is a structural break and carries no information about normal
   seasonality or growth; those months are masked in every fitted component.
2. Seasonality after reopening resembles the last unmasked years.
3. All inputs for month T are available when forecasting from T (publication lag ignored).
4. Festival dates are known in advance; they are the only future-dated inputs.

## Validation

Rolling-origin backtest, refit at every origin, 317,952 forecasts across 8 models and
2 COVID policies.

| window | origins (h=1) | selected model MASE | best baseline | baseline MASE | APE difference, ML minus baseline (95% CI) |
|---|---|---|---|---|---|
| pre-COVID | 61 | 0.93 | SARIMA(0,1,1)(0,1,1)12 | 0.92 | +0.22 (+0.05 to +0.47), best ML variant |
| post-reopening, mask | 42 | 1.22 | recent level x seasonal index | 1.27 | +0.35 (-0.16 to +1.16) |

Interval coverage of the selected model (rolling split-conformal, nominal 80% / 95%):
pre-COVID 83.1% / 96.1%; post-reopening
72.5% / 91.0%.

## Known limitations

- Not shown to be better than the fallback; selected on the window it is reported on. It has the
  lowest MASE in 1 of 5 scoring start dates; from 2025-03 the lowest is
  seasonal naive (1.08 against 1.16).
- Intervals under-cover after reopening.
- Trees cannot extrapolate: inputs outside the training range are predicted as if at its edge.
  The data-drift check exists for this reason.
- Without the mask the model is unusable after 2020 (MASE 14.56 against
  1.22).
- Small markets have errors several times those of the total.

## Operational requirements

- **Inputs each month:** the three raw tables read by the model (arrivals, exchange rates,
  Changi traffic); `scripts/fetch_data.py --force` then `python -m sva.cli score`.
- **Monitoring:** `python -m sva.cli monitor --artifact ...` after each data release; exit
  code 2 means an alarm. Performance alarm: 3-month mean absolute log error of the 1-month
  forecasts above the artifact's threshold. Data alarm: more than 25% of series
  with an input outside the trailing 36-month 99% band.
- **On alarm:** check for a data revision or definition change first; if the shift is real,
  retrain, re-base the threshold, and consider the fallback while fewer than 24 post-shift
  errors are available for interval calibration.
- **Retraining:** `python -m sva.cli retrain`. In a 12-month frozen-model test from
  2025-09, a frozen artifact scored 0.085 against 0.087 for
  monthly retraining, so retraining cadence is not critical in a stable period.
- **Reproducibility:** the artifact records the SHA-256 fingerprint of its input files and
  library versions; `run_all.py` refuses to reuse a backtest made from different data.

## Monitor backtest

Replayed from 2015-01: 0 performance alarms and
0 data alarms in the 61 months before 2020-02; both fired
on 2020-02 data. A PSI > 0.25 rule against a fixed reference alarmed in
59 of those 61 months and was rejected.
