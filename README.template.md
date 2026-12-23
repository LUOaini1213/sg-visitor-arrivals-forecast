# sg-visitor-arrivals-forecast

Monthly forecasts of Singapore's international visitor arrivals (total and the {{n_markets}}
largest source markets), a source-market segmentation, and the operational pieces around a
forecast: retrain/score CLI, model card, drift monitor with a backtest, and a stakeholder brief.
All on public data ({{first_month}} to {{last_month}}).

**Found.** (MASE is the mean absolute error divided by that of a same-month-last-year forecast before
{{pre_eval_start}}; lower is better.)

- LightGBM is not shown to beat simple baselines. Before COVID: MASE {{pre_best_ml_mase}} against
  {{pre_best_baseline_mase}} for {{pre_best_baseline}}. After reopening: {{post_mask_best_ml_mase}} against
  {{post_mask_best_baseline_mase}} for a recent level times a seasonal index (difference averaged by origin
  {{post_mask_mase_diff}}, 95% interval {{post_mask_mase_lo}} to {{post_mask_mase_hi}}).
- The post-reopening choice of LightGBM depends on where scoring starts: it is lowest in
  {{sens_n_champion}} of {{sens_n}} start dates tried. From {{sens_last_origin}} on the best is {{sens_last_best}}
  ({{sens_last_best_mase}} against {{sens_last_champ_mase}}).
- Treating {{covid_start}} to {{covid_end}} as missing cuts the LightGBM MASE from {{post_asis_champ_mase}} to
  {{post_mask_champ_mase}}.

**Main limits.** The 80% intervals held {{cov_post_champ_roll_80}}% of the time after reopening (too narrow);
{{n_origins_post_mask_h1}} post-reopening origins; revised data, so the publication lag is ignored.

> **What this is.** A personal project on public data, built in November 2026 with AI assistance
> (code and text were drafted with an AI coding assistant and checked by running them). It is
> **not affiliated with, endorsed by, or built for the Singapore Tourism Board**, and it uses no
> internal or non-public data. The result numbers in this README are written by `run_all.py`
> from the files in `results/`. `tests/test_readme_numbers.py` checks that the text matches those
> files, and recomputes the accuracy tables and model comparison from the committed forecasts.
>
> **What is not claimed.** No production deployment, no cloud platform, no stakeholder ever
> used this. The "operational" parts are a local CLI and a replayed backtest. Forecasts are
> statistical extrapolations of published monthly counts, not official projections.

Documents: [stakeholder brief](brief/BRIEF.md) · [model card](docs/MODEL_CARD.md) ·
[data sources, licences, hashes](DATA_SOURCES.md)

## Reproduce

Python 3.11 (the pinned numpy and pandas have no wheels for 3.12 and later).

```bash
python -m pip install -r requirements.txt
python run_all.py                 # evaluation, segmentation, monitor, artifacts, documents
python run_all.py --backtest      # also re-run the rolling-origin backtest (slow: every ETS and SARIMA fit)
python -m pytest                  # {{n_tests}} tests
python scripts/mutation_test.py   # break the code on purpose, check the tests notice
python scripts/fetch_data.py --force   # take a new data snapshot (public endpoints, no key)
```

## 1. Problem framing

The planning question behind the forecast: how many visitors to expect in each of the next
12 months, in total and by source market, with an honest range, so that capacity and marketing
decisions do not rest on a single number. That gives the modelling objectives:

| business need | data science objective | how it is checked here |
|---|---|---|
| a number per market per month, up to a year out | point forecasts at horizons 1-12 for {{n_series}} series | rolling-origin backtest, MAPE and MASE by horizon |
| a range, not just a number | 80% and 95% intervals | empirical coverage on forecasts the calibration never saw |
| is a complex model worth maintaining? | compare against simple baselines first | same origins, same data cut-off, for every model |
| the series broke in 2020 | an explicit COVID policy | the same models with and without the policy |
| will we know when it stops working? | drift monitor | replay over 2015-2026, counting false alarms |

Series: `Total` and the top {{n_markets}} individual markets by 2019 arrivals ({{markets_list}}).

## 2. Data

{{n_datasets}} public tables from data.gov.sg (SingStat, STB, CAAS, MAS and MOM series), all under
the Singapore Open Data Licence v1.0. The snapshot used is committed in `data/raw/` with
URL, last-updated time and SHA-256 per file ([DATA_SOURCES.md](DATA_SOURCES.md)).

- Arrivals by place of residence, monthly (the forecast target), {{first_month}} to {{last_month}}.
- Arrivals by length of stay, total visitor days, hotel statistics, quarterly tourism receipts
  (context and the visitor-days question in section 5).
- Exchange rates and Changi aircraft / passenger arrivals (covariates, only as known at the origin).
- STB visitor days by market, 2013-2015 (the only table I found with visitor days by market).

Things to know about the data: arrivals exclude Malaysian citizens arriving by land (STB
definition); the length-of-stay table counts departures, so its totals differ from the
arrivals table; tourism receipts were re-based in 2016.

## 3. Forecasting

### 3.1 Protocol

- **Rolling origin.** For every origin month T from {{first_origin}} to {{last_origin}} each model is
  refitted on data dated T or earlier and forecasts T+1 to T+12. {{n_forecasts}} forecasts in total,
  {{n_failed_fits}} fits that raised an error. ETS is fitted from a cold start at every origin;
  SARIMA starts from the previous origin's parameters.
- **Two evaluation windows.** Pre-COVID: origins from {{pre_eval_start}}, targets up to
  {{pre_last_target}} ({{n_origins_pre_h1}} origins at h=1, {{n_origins_pre_h12}} at h=12). Post-reopening: origins
  from {{post_eval_start}} ({{n_origins_post_mask_h1}} origins at h=1, {{n_origins_post_mask_h12}} at h=12). Forecasts made into
  or out of the closed-border months are not scored: no model could have been right, and
  including them would only measure who was wrong by the smallest absurd amount.
- **COVID handling, stated.** The months {{covid_start}} to {{covid_end}} are treated as a
  structural break. Two policies are compared on the post-reopening window: `asis` (use the
  series as published) and `mask` (those months are missing values for every fitted component:
  seasonal indices, the ETS/SARIMA likelihood via the Kalman filter, LightGBM training targets).
- **Models.** Seasonal naive; seasonal naive scaled by the recent year-on-year ratio; recent
  level times a seasonal index; ETS; SARIMA(0,1,1)(0,1,1)12 with fixed order; and one global
  LightGBM across all series and horizons that predicts the log residual over the
  level-times-seasonal baseline, in three feature sets (lags; plus source-market holiday
  positions for Chinese New Year, Eid al-Fitr, Diwali and Easter; plus exchange-rate and Changi
  air-traffic growth). LightGBM hyperparameters were fixed in advance and not tuned.
- **Metrics.** MAPE for `Total`; mean of the market MAPEs; MASE (scaled by each series'
  seasonal-naive error before {{pre_eval_start}}) averaged over all series and horizons.

### 3.2 Pre-COVID window

MAPE in %, lower is better.

{{table_pre}}

The best baseline ({{pre_best_baseline}}, MASE {{pre_best_baseline_mase}}) and the best LightGBM
variant ({{pre_best_ml}}, MASE {{pre_best_ml_mase}}) are level on MASE. On absolute percentage
error averaged over series and horizons, LightGBM minus the baseline is {{pre_boot_diff}}
percentage points (95% moving-block bootstrap over origins: {{pre_boot_lo}} to {{pre_boot_hi}};
{{pre_boot_verdict}}); on MASE it is {{pre_mase_diff}} ({{pre_mase_lo}} to {{pre_mase_hi}};
{{pre_mase_verdict}}). **On stable data the machine-learning model did not beat a two-parameter
SARIMA.** LightGBM is better on `Total` at long horizons and no better on individual markets.
Holiday and FX/air covariates changed little on average.

### 3.3 Post-reopening window

With the series used as published (`asis`):

{{table_post_asis}}

With the COVID months masked (`mask`):

{{table_post_mask}}

- **The COVID policy matters more than the model class.** Masking takes the champion's MASE
  from {{post_asis_champ_mase}} to {{post_mask_champ_mase}} and SARIMA's from
  {{post_asis_sarima_mase}} to {{post_mask_sarima_mase}}. Seasonal naive has nothing to fit, so
  the policy cannot help it.
- **Best baseline vs best ML.** {{post_mask_best_baseline}} (MASE {{post_mask_best_baseline_mase}})
  vs {{post_mask_best_ml}} (MASE {{post_mask_best_ml_mase}}); difference in absolute percentage
  error {{post_mask_boot_diff}} points ({{post_mask_boot_lo}} to {{post_mask_boot_hi}};
  {{post_mask_boot_verdict}}), in MASE {{post_mask_mase_diff}} ({{post_mask_mase_lo}} to
  {{post_mask_mase_hi}}; {{post_mask_mase_verdict}}). MASE favours LightGBM and percentage error the
  baseline; the two are not distinguishable on {{n_origins_post_mask_h1}} origins.
- **ETS and SARIMA did badly here** even with masking. A likely reason, not tested, is that their
  trend components extrapolate the recovery ramp.

Mean MAPE over all series and horizons by target year (`mask`):

{{table_post_by_year}}

Seasonal naive goes from {{snaive_first_year}}% in {{post_first_year}} to {{snaive_last_year}}% in
{{post_last_year}}, below the champion's {{champ_last_year}}%; the level-times-seasonal baseline is at
{{level_last_year}}%. The champion's lead comes from the 2023 and 2024 targets.

MASE when only origins from a later month are scored (`mask`):

{{table_sensitivity}}

**Selected model.** By the rule in `sva/stages.py` (lowest MASE on the post-reopening window under
`mask`) the champion is **{{champion}}**. The rule was applied to the same window the table
reports, so the champion's numbers are optimistic, and the margin over the level-times-seasonal
baseline is within noise. It is the lowest in {{sens_n_champion}} of the {{sens_n}} start dates above, so the
data do not support preferring it for forecasts made now; the baseline is the simpler choice.

![accuracy by horizon](results/fig_accuracy_by_horizon.png)

### 3.4 Intervals and coverage

Intervals are split-conformal on the log scale: for each model, series and horizon, the radius
is a quantile of the absolute errors of earlier forecasts whose target month was already
published at the origin (at least 24 of them). Coverage is counted on the forecasts themselves.
The half-width shown is the upper side, exp(radius) - 1; the lower side is smaller.

Pre-COVID window ({{cov_pre_n}} forecasts with an interval):

{{table_cov_pre}}

Post-reopening window, `mask` policy ({{cov_post_n}} forecasts):

{{table_cov_post}}

- Before COVID the conformal intervals are close to nominal ({{cov_pre_champ_roll_80}}% and
  {{cov_pre_champ_roll_95}}% for the champion).
- After reopening they **under-cover**: {{cov_post_champ_roll_80}}% and {{cov_post_champ_roll_95}}% for the
  champion. The calibration errors come from a calmer period. SARIMA's own Gaussian intervals
  do reach {{cov_post_sarima_native_80}}% and {{cov_post_sarima_native_95}}%, but only by being about
  +/-{{sarima_native_post_halfwidth80}}% wide at the 80% level against +/-{{mask_post_champ_halfwidth80}}%.
- Under `asis` the calibration pool contains the COVID errors and the champion's median 80%
  half-width becomes +/-{{asis_post_champ_halfwidth80}}%, which is useless.

Champion coverage by target year (rolling calibration):

{{table_cov_by_year}}

Coverage recovers from {{cov80_first_year}}% to {{cov80_last_year}}% at the 80% level as post-reopening
errors fill the calibration window. Intervals issued today should be read with that history.

## 4. Latest forecast

Artifact `{{prod_artifact}}`, trained on data to {{prod_cutoff}}.

{{table_forecast_total}}

Sum over {{fc_first_month}} to {{fc_last_month}}: {{fc_total_12m}} arrivals, {{fc_total_vs_last12}}% against the
latest 12 published months. All {{n_series}} series are in `results/forecast_latest.csv`.

![forecast](results/fig_forecast_total.png)

## 5. Segmentation and one business question

### 5.1 Markets by seasonality and recovery

{{seg_n_markets}} markets with at least {{seg_min_arrivals}} arrivals in 2019. Each market's
seasonal shape is its arrivals per day by calendar month relative to the year's mean, averaged
over 2015-2019; Ward clustering on those 12 numbers, with the number of clusters chosen by
silhouette.

{{table_clusters}}

The structure is weak: silhouette {{seg_silhouette}} at k={{seg_k}}; refitting with one year left
out gives adjusted Rand indices from {{seg_ari_min}} to {{seg_ari_max}} against the full fit. The
clusters are a reading aid, not market types.

Recovery, latest 12 months ({{recovery_window}}) against calendar 2019: total arrivals at
{{recovery_total}}%, {{n_above_2019}} of {{seg_n_markets}} markets above their 2019 level.

{{table_recovery_top}}

The last column is the first month in which the latest three months together reached 90% of the
same three months of 2019. It need not last: Eid and Chinese New Year fall in different months
each year, and Indonesia passed it once and is well below it over the latest 12 months.

### 5.2 Which markets carry visitor days in the low months?

Low months are the four calendar months with the fewest total visitor days per day over
2013-2019: **{{low_months}}** (index {{low_index_min}} at the lowest against {{peak_index_max}} at the
peak; 2024-2025 gives {{low_months_same_recent}}).

Measured part: STB's 2013-2015 table of visitor days for {{n_stb_markets}} markets
({{stb_coverage}}% of total visitor days). Estimated part: recent arrivals times each market's
2013-2015 length of stay for that calendar month.

{{table_low_months}}

- **Volume.** {{low_top3}} supplied {{low_top3_share}}% of low-month visitor days in 2013-2015.
- **Over-indexing** (larger share in low months than in other months, among markets with at
  least 3% share): {{low_over_markets}}. Under-indexing: {{low_under_markets}}.
- **How far to trust the estimate.** The fixed-length-of-stay estimate overstates published
  total visitor days by a factor of {{est_ratio_mean}} on average over {{est_window}} (monthly range
  {{est_ratio_min}} to {{est_ratio_max}}). Shares are less sensitive to that than levels, but the
  recent columns are an estimate, and I found no public market-level table after 2015.

The same two tables are produced by SQL (`sql/`, SQLite) and checked against pandas in
`tests/test_sql.py`.

## 6. Operationalisation

```bash
python -m sva.cli retrain --cutoff {{prod_cutoff}}             # fit, write models/<model>_<cutoff>/
python -m sva.cli score --artifact models/{{prod_artifact}}    # 12 months ahead, no refit
python -m sva.cli monitor --artifact models/{{prod_artifact}}  # exit code 2 on alarm
```

An artifact holds the model, its metadata (training cut-off, data fingerprint, library
versions, feature list), interval radii, and the monitor's performance threshold. Scoring an
artifact against newer data never refits it.

### Drift monitor and its backtest

Two checks, replayed month by month from {{mon_first_checked}} for the champion's one-month-ahead
forecasts, with thresholds set from data before that month:

| check | rule | alarms in the {{mon_months_before}} months before the break | first alarm from {{covid_start}} |
|---|---|---|---|
| performance | 3-month mean absolute log error above reference mean + 3 sd | {{mon_perf_alarms_before}} | {{mon_perf_first}} |
| data, out-of-band share | more than {{mon_tail_alarm}}% of series have an input outside the trailing 36-month 99% band | {{mon_data_alarms_before}} | {{mon_data_first}} |
| data, PSI > 0.25 vs fixed reference | textbook rule, for comparison | {{mon_psi_alarms_before}} | {{mon_psi_first}} |

- Both working checks fire on the February 2020 data (performance metric {{mon_perf_break_metric}}
  against a threshold of {{mon_perf_threshold}}; {{mon_tail_break}}% of series out of band against a
  pre-break maximum of {{mon_tail_before_max}}%). Neither is early: monthly data cannot show a
  break before the month is published.
- **The textbook PSI rule failed**: it alarmed in {{mon_psi_alarms_before}} of {{mon_months_before}}
  quiet months (median PSI {{mon_psi_median_before}}), because six months of {{n_series}} series is too few
  points for ten bins and growth rates drift slowly. It is reported and not used.
- The {{mon_tail_alarm}}% threshold of the out-of-band rule was chosen after seeing this backtest,
  so its zero false alarms are in-sample.
- Data-check alarms after the masked months: {{mon_data_recovery_alarms}}. This replay uses inputs
  built from the series as published. The artifact and `sva.cli monitor` mask the COVID months; on
  those inputs the alarms are {{mon_data_recovery_alarms_mask}}.
- Under the `asis` policy the performance alarm never clears (last alarm {{mon_perf_asis_last}}).
  Under `mask`, with the pre-COVID threshold kept, {{mon_mask_alarm_n}} of {{mon_mask_checked}} months from
  {{mon_mask_first_checked}} still alarm: post-reopening errors are higher than 2013-2014 errors, and
  the threshold has to be re-based at retraining (the artifacts do this).

![monitor](results/fig_monitor_backtest.png)

### Does monthly retraining help?

Train once at {{demo_cutoff}}, then score the next {{demo_months}} months with the frozen artifact:
mean absolute log error {{demo_frozen_err}} frozen vs {{demo_retrained_err}} with monthly retraining
(frozen better in {{demo_frozen_better}} of {{demo_months}} months; {{demo_alarms}} performance alarms
against a threshold of {{demo_threshold}}). Over this year monthly retraining bought nothing measurable.

## 7. Context from the other tables

Latest 12 months against 2019: arrivals {{arrivals_last12}} vs {{arrivals_2019}}; visitor days
{{vd_last12}} vs {{vd_2019}} ({{vd_recovery}}%); average length of stay {{los_last12}} vs {{los_2019}} days;
gazetted-hotel occupancy {{occ_last12}}% vs {{occ_2019}}%; average room rate S${{arr_last12}} vs
S${{arr_2019}}. Tourism receipts over {{receipts_window}}: S${{receipts_last4q}} million against
S${{receipts_2019}} million in 2019, i.e. S${{rpvd_last4q}} vs S${{rpvd_2019}} per visitor day in
nominal dollars. Year-on-year growth in visitor days and in hotel gross lettings correlate at
{{corr_vd_lettings}} over 2009-2019. These are descriptive; nothing here is modelled.

## 8. Tests

`python -m pytest` runs {{n_tests}} tests: hand-computed metric values, parsing, the holiday
table against MOM's published dates, leakage tests (changing every value after an origin must
not change any feature row or any forecast made at that origin, for every model), interval
and monitor behaviour on synthetic series, SQL against pandas, the CLI end to end, and the
text of this README against `results/`, whose accuracy tables are recomputed from the forecasts.

Mutation check (`scripts/mutation_test.py`, recorded in `results/mutation_report.json`):
{{mut_caught}} of {{mut_total}} deliberate faults made at least one test fail, including a feature
that reads next month's value and a training filter that lets future targets in. Each fault is
applied to a temporary copy of the repository, the suite is run, and the file is restored and
its hash checked.

{{table_mutants}}

`.github/workflows/ci.yml` runs the tests on Python 3.11 with the pinned `requirements.txt` and
checks that the documents re-render byte for byte from `results/`.

## 9. Limits

- One snapshot of revised official statistics; real-time vintages are not available, so the
  backtest uses final figures and ignores the publication lag of about a month.
- {{n_origins_post_mask_h1}} post-reopening origins is a small sample; rankings there are provisional.
- The champion was selected on the window it is reported on, and a later start changes the choice.
- The monitor's 3-sd rule and the bootstrap's 12-month block were not varied in the results above.
- Holiday dates before 2020 were typed in from calendars and are accurate to a day or so;
  only 2020-2027 are checked against an official table.
- No price, flight-schedule, event or marketing data: the covariates are what is public.
- Visitor days by market after 2015 are estimated, not measured.
- Not validated by anyone who plans with these numbers.

## Licence

Code: MIT. Data: Singapore Open Data Licence v1.0, see [DATA_SOURCES.md](DATA_SOURCES.md).
Author: Wenjie Luo ([LUOaini1213](https://github.com/LUOaini1213)), MSc Civil Engineering
(Transport), National University of Singapore.
