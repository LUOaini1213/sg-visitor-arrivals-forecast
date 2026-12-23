# Model card: monthly visitor-arrivals forecaster

Generated from `results/` by `run_all.py`. Personal project on public data; not affiliated with
the Singapore Tourism Board; never deployed.

## Model

- **Selected model:** {{champion}} (`{{champion_id}}`), artifact `models/{{prod_artifact}}`,
  trained on data to {{prod_cutoff}}.
- **Type:** one global gradient-boosted tree model (LightGBM) over {{n_series}} series and
  horizons 1-12. It predicts the log residual of the actual over a transparent baseline (mean
  deseasonalised level of the last 3 months plus the target month's seasonal factor, estimated
  from the last 5 complete, unmasked calendar years).
- **Training rows:** {{prod_train_rows}}; **features:** {{prod_n_features}} (series id, horizon,
  target month, deviations of the last 2 months from the level, 3- and 12-month level change,
  seasonal factor, holiday-window shares for the target and origin months, exchange-rate change,
  Changi aircraft and passenger arrival growth).
- **Hyperparameters:** fixed in advance (`sva/models.py`, `LGBM_PARAMS`), not tuned.
- **Libraries:** {{prod_versions}}.
- **Fallback:** recent level x seasonal index (`level_seasonal`), which needs no training and
  performed alike (see below).

## Intended use

Monthly planning-level forecasts of international visitor arrivals to Singapore, total and for
{{n_markets}} source markets, 1-12 months ahead, with intervals. Not for: daily or weekly
planning, markets outside the {{n_markets}}, scenario analysis of policy changes, or any use
that needs an official figure.

## Data

Public monthly arrivals by place of residence, {{first_month}} to {{last_month}}, plus public
exchange rates and Changi air traffic (see `DATA_SOURCES.md`). Final, revised figures; no
real-time vintages.

## Assumptions

1. {{covid_start}} to {{covid_end}} is a structural break and carries no information about normal
   seasonality or growth; those months are masked in every fitted component.
2. Seasonality after reopening resembles the last unmasked years.
3. All inputs for month T are available when forecasting from T (publication lag ignored).
4. Festival dates are known in advance; they are the only future-dated inputs.

## Validation

Rolling-origin backtest, refit at every origin, {{n_forecasts}} forecasts across 8 models and
2 COVID policies.

| window | origins (h=1) | selected model MASE | best baseline | baseline MASE | APE difference, ML minus baseline (95% CI) |
|---|---|---|---|---|---|
| pre-COVID | {{n_origins_pre_h1}} | {{pre_lgbm_full_mase}} | {{pre_best_baseline}} | {{pre_best_baseline_mase}} | {{pre_boot_diff}} ({{pre_boot_lo}} to {{pre_boot_hi}}), best ML variant |
| post-reopening, mask | {{n_origins_post_mask_h1}} | {{post_mask_champ_mase}} | {{post_mask_best_baseline}} | {{post_mask_best_baseline_mase}} | {{post_mask_boot_diff}} ({{post_mask_boot_lo}} to {{post_mask_boot_hi}}) |

Interval coverage of the selected model (rolling split-conformal, nominal 80% / 95%):
pre-COVID {{cov_pre_champ_roll_80}}% / {{cov_pre_champ_roll_95}}%; post-reopening
{{cov_post_champ_roll_80}}% / {{cov_post_champ_roll_95}}%.

## Known limitations

- Not shown to be better than the fallback; selected on the window it is reported on. It has the
  lowest MASE in {{sens_n_champion}} of {{sens_n}} scoring start dates; from {{sens_last_origin}} the lowest is
  {{sens_last_best}} ({{sens_last_best_mase}} against {{sens_last_champ_mase}}).
- Intervals under-cover after reopening.
- Trees cannot extrapolate: inputs outside the training range are predicted as if at its edge.
  The data-drift check exists for this reason.
- Without the mask the model is unusable after 2020 (MASE {{post_asis_champ_mase}} against
  {{post_mask_champ_mase}}).
- Small markets have errors several times those of the total.

## Operational requirements

- **Inputs each month:** the three raw tables read by the model (arrivals, exchange rates,
  Changi traffic); `scripts/fetch_data.py --force` then `python -m sva.cli score`.
- **Monitoring:** `python -m sva.cli monitor --artifact ...` after each data release; exit
  code 2 means an alarm. Performance alarm: 3-month mean absolute log error of the 1-month
  forecasts above the artifact's threshold. Data alarm: more than {{mon_tail_alarm}}% of series
  with an input outside the trailing 36-month 99% band.
- **On alarm:** check for a data revision or definition change first; if the shift is real,
  retrain, re-base the threshold, and consider the fallback while fewer than 24 post-shift
  errors are available for interval calibration.
- **Retraining:** `python -m sva.cli retrain`. In a 12-month frozen-model test from
  {{demo_cutoff}}, a frozen artifact scored {{demo_frozen_err}} against {{demo_retrained_err}} for
  monthly retraining, so retraining cadence is not critical in a stable period.
- **Reproducibility:** the artifact records the SHA-256 fingerprint of its input files and
  library versions; `run_all.py` refuses to reuse a backtest made from different data.

## Monitor backtest

Replayed from {{mon_first_checked}}: {{mon_perf_alarms_before}} performance alarms and
{{mon_data_alarms_before}} data alarms in the {{mon_months_before}} months before {{covid_start}}; both fired
on {{mon_perf_first}} data. A PSI > 0.25 rule against a fixed reference alarmed in
{{mon_psi_alarms_before}} of those {{mon_months_before}} months and was rejected.
