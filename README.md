# sg-visitor-arrivals-forecast

Monthly forecasts of Singapore's international visitor arrivals (total and the 15
largest source markets), a source-market segmentation, and the operational pieces around a
forecast: retrain/score CLI, model card, drift monitor with a backtest, and a stakeholder brief.
All on public data (2008-01 to 2026-09).

**Found.** (MASE is the mean absolute error divided by that of a same-month-last-year forecast before
2014-12; lower is better.)

- LightGBM is not shown to beat simple baselines. Before COVID: MASE 0.93 against
  0.92 for SARIMA(0,1,1)(0,1,1)12. After reopening: 1.22 against
  1.27 for a recent level times a seasonal index (difference averaged by origin
  -0.029, 95% interval -0.089 to +0.056).
- The post-reopening choice of LightGBM depends on where scoring starts: it is lowest in
  1 of 5 start dates tried. From 2025-03 on the best is seasonal naive
  (1.08 against 1.16).
- Treating 2020-02 to 2022-03 as missing cuts the LightGBM MASE from 14.56 to
  1.22.

**Main limits.** The 80% intervals held 72.5% of the time after reopening (too narrow);
42 post-reopening origins; revised data, so the publication lag is ignored.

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
python -m pytest                  # 63 tests
python scripts/mutation_test.py   # break the code on purpose, check the tests notice
python scripts/fetch_data.py --force   # take a new data snapshot (public endpoints, no key)
```

## 1. Problem framing

The planning question behind the forecast: how many visitors to expect in each of the next
12 months, in total and by source market, with an honest range, so that capacity and marketing
decisions do not rest on a single number. That gives the modelling objectives:

| business need | data science objective | how it is checked here |
|---|---|---|
| a number per market per month, up to a year out | point forecasts at horizons 1-12 for 16 series | rolling-origin backtest, MAPE and MASE by horizon |
| a range, not just a number | 80% and 95% intervals | empirical coverage on forecasts the calibration never saw |
| is a complex model worth maintaining? | compare against simple baselines first | same origins, same data cut-off, for every model |
| the series broke in 2020 | an explicit COVID policy | the same models with and without the policy |
| will we know when it stops working? | drift monitor | replay over 2015-2026, counting false alarms |

Series: `Total` and the top 15 individual markets by 2019 arrivals (China, Indonesia, India, Malaysia, Australia, Japan, Philippines, USA, South Korea, United Kingdom, Vietnam, Thailand, Hong Kong SAR, Taiwan, Germany).

## 2. Data

9 public tables from data.gov.sg (SingStat, STB, CAAS, MAS and MOM series), all under
the Singapore Open Data Licence v1.0. The snapshot used is committed in `data/raw/` with
URL, last-updated time and SHA-256 per file ([DATA_SOURCES.md](DATA_SOURCES.md)).

- Arrivals by place of residence, monthly (the forecast target), 2008-01 to 2026-09.
- Arrivals by length of stay, total visitor days, hotel statistics, quarterly tourism receipts
  (context and the visitor-days question in section 5).
- Exchange rates and Changi aircraft / passenger arrivals (covariates, only as known at the origin).
- STB visitor days by market, 2013-2015 (the only table I found with visitor days by market).

Things to know about the data: arrivals exclude Malaysian citizens arriving by land (STB
definition); the length-of-stay table counts departures, so its totals differ from the
arrivals table; tourism receipts were re-based in 2016.

## 3. Forecasting

### 3.1 Protocol

- **Rolling origin.** For every origin month T from 2012-12 to 2026-08 each model is
  refitted on data dated T or earlier and forecasts T+1 to T+12. 317,952 forecasts in total,
  0 fits that raised an error. ETS is fitted from a cold start at every origin;
  SARIMA starts from the previous origin's parameters.
- **Two evaluation windows.** Pre-COVID: origins from 2014-12, targets up to
  2020-01 (61 origins at h=1, 50 at h=12). Post-reopening: origins
  from 2023-03 (42 origins at h=1, 31 at h=12). Forecasts made into
  or out of the closed-border months are not scored: no model could have been right, and
  including them would only measure who was wrong by the smallest absurd amount.
- **COVID handling, stated.** The months 2020-02 to 2022-03 are treated as a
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
  seasonal-naive error before 2014-12) averaged over all series and horizons.

### 3.2 Pre-COVID window

MAPE in %, lower is better.

| model | Total h=1 | Total h=3 | Total h=6 | Total h=12 | markets h=1 | markets h=3 | markets h=6 | markets h=12 | MASE (all, h 1-12) |
|---|---|---|---|---|---|---|---|---|---|
| seasonal naive | 5.3 | 5.3 | 5.4 | 5.5 | 8.7 | 8.7 | 8.7 | 8.8 | 1.07 |
| seasonal naive x recent YoY | 3.2 | 4.1 | 5.1 | 6.1 | 7.4 | 8.4 | 9.5 | 11.0 | 1.09 |
| recent level x seasonal index | 3.2 | 3.8 | 4.8 | 6.1 | 6.6 | 7.6 | 8.4 | 8.7 | 0.99 |
| ETS (damped trend, seasonal) | 2.9 | 3.7 | 4.4 | 5.1 | 6.6 | 7.8 | 8.8 | 8.9 | 1.02 |
| SARIMA(0,1,1)(0,1,1)12 | 2.7 | 3.4 | 4.2 | 4.4 | 6.3 | 7.2 | 8.3 | 8.8 | 0.92 |
| LightGBM, lags only | 3.4 | 3.5 | 3.5 | 3.6 | 6.8 | 7.6 | 8.4 | 9.1 | 0.93 |
| LightGBM + holidays | 3.2 | 3.7 | 4.0 | 3.8 | 6.7 | 7.6 | 8.5 | 8.8 | 0.94 |
| LightGBM + holidays + FX/air | 2.9 | 3.5 | 4.0 | 3.7 | 6.7 | 7.6 | 8.4 | 8.6 | 0.93 |

The best baseline (SARIMA(0,1,1)(0,1,1)12, MASE 0.92) and the best LightGBM
variant (LightGBM, lags only, MASE 0.93) are level on MASE. On absolute percentage
error averaged over series and horizons, LightGBM minus the baseline is +0.22
percentage points (95% moving-block bootstrap over origins: +0.05 to +0.47;
the interval excludes zero); on MASE it is +0.005 (-0.014 to +0.033;
the interval includes zero). **On stable data the machine-learning model did not beat a two-parameter
SARIMA.** LightGBM is better on `Total` at long horizons and no better on individual markets.
Holiday and FX/air covariates changed little on average.

### 3.3 Post-reopening window

With the series used as published (`asis`):

| model | Total h=1 | Total h=3 | Total h=6 | Total h=12 | markets h=1 | markets h=3 | markets h=6 | markets h=12 | MASE (all, h 1-12) |
|---|---|---|---|---|---|---|---|---|---|
| seasonal naive | 17.0 | 14.5 | 11.7 | 8.3 | 19.4 | 16.8 | 14.4 | 11.9 | 1.58 |
| seasonal naive x recent YoY | 19.0 | 32.4 | 49.2 | 69.9 | 28.1 | 50.4 | 78.2 | 124.2 | 8.20 |
| recent level x seasonal index | 31.3 | 47.6 | 65.9 | 18.0 | 38.8 | 60.8 | 83.0 | 25.6 | 6.44 |
| ETS (damped trend, seasonal) | 9.2 | 14.5 | 20.2 | 8.3 | 14.2 | 20.9 | 25.2 | 12.3 | 2.36 |
| SARIMA(0,1,1)(0,1,1)12 | 9.8 | 15.2 | 21.1 | 8.5 | 15.5 | 22.7 | 28.5 | 14.3 | 2.70 |
| LightGBM, lags only | 81.1 | 82.1 | 185.1 | 365.5 | 91.5 | 105.7 | 203.7 | 420.8 | 27.66 |
| LightGBM + holidays | 71.7 | 78.4 | 198.4 | 319.0 | 81.6 | 102.1 | 216.9 | 330.4 | 25.49 |
| LightGBM + holidays + FX/air | 51.3 | 54.4 | 117.9 | 199.4 | 54.8 | 68.7 | 131.6 | 207.5 | 14.56 |

With the COVID months masked (`mask`):

| model | Total h=1 | Total h=3 | Total h=6 | Total h=12 | markets h=1 | markets h=3 | markets h=6 | markets h=12 | MASE (all, h 1-12) |
|---|---|---|---|---|---|---|---|---|---|
| seasonal naive | 17.0 | 14.5 | 11.7 | 8.3 | 19.4 | 16.8 | 14.4 | 11.9 | 1.58 |
| seasonal naive x recent YoY | 19.0 | 32.4 | 49.2 | 69.9 | 28.1 | 50.4 | 78.2 | 124.2 | 8.20 |
| recent level x seasonal index | 7.1 | 7.7 | 7.6 | 9.3 | 10.3 | 11.3 | 11.5 | 12.3 | 1.27 |
| ETS (damped trend, seasonal) | 7.2 | 12.6 | 15.5 | 27.6 | 11.4 | 15.7 | 19.5 | 27.7 | 2.04 |
| SARIMA(0,1,1)(0,1,1)12 | 7.9 | 11.3 | 17.6 | 20.9 | 11.0 | 14.9 | 16.9 | 16.7 | 1.83 |
| LightGBM, lags only | 5.7 | 6.4 | 6.9 | 7.7 | 9.9 | 11.3 | 11.9 | 14.5 | 1.27 |
| LightGBM + holidays | 5.5 | 6.7 | 6.1 | 7.6 | 10.0 | 11.4 | 11.6 | 14.3 | 1.25 |
| LightGBM + holidays + FX/air | 5.6 | 6.8 | 6.3 | 7.2 | 10.0 | 11.3 | 11.6 | 13.8 | 1.22 |

- **The COVID policy matters more than the model class.** Masking takes the champion's MASE
  from 14.56 to 1.22 and SARIMA's from
  2.70 to 1.83. Seasonal naive has nothing to fit, so
  the policy cannot help it.
- **Best baseline vs best ML.** recent level x seasonal index (MASE 1.27)
  vs LightGBM + holidays + FX/air (MASE 1.22); difference in absolute percentage
  error +0.35 points (-0.16 to +1.16;
  the interval includes zero), in MASE -0.029 (-0.089 to
  +0.056; the interval includes zero). MASE favours LightGBM and percentage error the
  baseline; the two are not distinguishable on 42 origins.
- **ETS and SARIMA did badly here** even with masking. A likely reason, not tested, is that their
  trend components extrapolate the recovery ramp.

Mean MAPE over all series and horizons by target year (`mask`):

| model | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| seasonal naive | 34.8 | 16.0 | 10.3 | 10.8 |
| seasonal naive x recent YoY | 315.0 | 104.8 | 17.3 | 12.1 |
| recent level x seasonal index | 12.7 | 13.2 | 10.3 | 10.1 |
| ETS (damped trend, seasonal) | 23.2 | 25.8 | 16.7 | 15.3 |
| SARIMA(0,1,1)(0,1,1)12 | 25.7 | 17.5 | 13.0 | 13.2 |
| LightGBM, lags only | 14.7 | 12.5 | 10.9 | 11.6 |
| LightGBM + holidays | 14.0 | 12.7 | 10.9 | 11.3 |
| LightGBM + holidays + FX/air | 12.3 | 12.3 | 11.0 | 11.2 |

Seasonal naive goes from 34.8% in 2023 to 10.8% in
2026, below the champion's 11.2%; the level-times-seasonal baseline is at
10.1%. The champion's lead comes from the 2023 and 2024 targets.

MASE when only origins from a later month are scored (`mask`):

| origins from | seasonal naive | recent level x seasonal index | ETS (damped trend, seasonal) | SARIMA(0,1,1)(0,1,1)12 | LightGBM, lags only | LightGBM + holidays | LightGBM + holidays + FX/air | lowest MASE |
|---|---|---|---|---|---|---|---|---|
| 2023-03 | 1.58 | 1.27 | 2.04 | 1.83 | 1.27 | 1.25 | 1.22 | LightGBM + holidays + FX/air |
| 2023-09 | 1.30 | 1.18 | 1.76 | 1.59 | 1.20 | 1.18 | 1.19 | LightGBM + holidays |
| 2024-03 | 1.17 | 1.12 | 1.71 | 1.54 | 1.17 | 1.16 | 1.18 | recent level x seasonal index |
| 2024-09 | 1.10 | 1.09 | 1.60 | 1.45 | 1.16 | 1.14 | 1.14 | recent level x seasonal index |
| 2025-03 | 1.08 | 1.09 | 1.66 | 1.51 | 1.20 | 1.18 | 1.16 | seasonal naive |

**Selected model.** By the rule in `sva/stages.py` (lowest MASE on the post-reopening window under
`mask`) the champion is **LightGBM + holidays + FX/air**. The rule was applied to the same window the table
reports, so the champion's numbers are optimistic, and the margin over the level-times-seasonal
baseline is within noise. It is the lowest in 1 of the 5 start dates above, so the
data do not support preferring it for forecasts made now; the baseline is the simpler choice.

![accuracy by horizon](results/fig_accuracy_by_horizon.png)

### 3.4 Intervals and coverage

Intervals are split-conformal on the log scale: for each model, series and horizon, the radius
is a quantile of the absolute errors of earlier forecasts whose target month was already
published at the origin (at least 24 of them). Coverage is counted on the forecasts themselves.
The half-width shown is the upper side, exp(radius) - 1; the lower side is smaller.

Pre-COVID window (9,600 forecasts with an interval):

| model | interval | 80% nominal | 95% nominal | median 80% half-width |
|---|---|---|---|---|
| seasonal naive | conformal, all past errors | 76.7 | 93.5 | +/-12.7% |
| seasonal naive | conformal, last 24 errors | 77.7 | 94.2 | +/-13.9% |
| SARIMA(0,1,1)(0,1,1)12 | conformal, all past errors | 83.2 | 96.7 | +/-11.9% |
| SARIMA(0,1,1)(0,1,1)12 | conformal, last 24 errors | 81.7 | 95.9 | +/-11.5% |
| SARIMA(0,1,1)(0,1,1)12 | model-based (Gaussian) | 88.1 | 97.4 | +/-14.3% |
| recent level x seasonal index | conformal, all past errors | 81.4 | 95.5 | +/-12.9% |
| recent level x seasonal index | conformal, last 24 errors | 80.2 | 95.4 | +/-12.9% |
| LightGBM + holidays + FX/air | conformal, all past errors | 88.2 | 97.4 | +/-16.0% |
| LightGBM + holidays + FX/air | conformal, last 24 errors | 83.1 | 96.1 | +/-13.4% |

Post-reopening window, `mask` policy (7,008 forecasts):

| model | interval | 80% nominal | 95% nominal | median 80% half-width |
|---|---|---|---|---|
| seasonal naive | conformal, all past errors | 64.3 | 86.2 | +/-15.2% |
| seasonal naive | conformal, last 24 errors | 74.1 | 90.4 | +/-20.2% |
| SARIMA(0,1,1)(0,1,1)12 | conformal, all past errors | 58.3 | 83.4 | +/-13.1% |
| SARIMA(0,1,1)(0,1,1)12 | conformal, last 24 errors | 68.9 | 89.5 | +/-18.7% |
| SARIMA(0,1,1)(0,1,1)12 | model-based (Gaussian) | 90.0 | 96.5 | +/-37.2% |
| recent level x seasonal index | conformal, all past errors | 68.3 | 87.9 | +/-13.8% |
| recent level x seasonal index | conformal, last 24 errors | 73.9 | 90.6 | +/-16.6% |
| LightGBM + holidays + FX/air | conformal, all past errors | 73.5 | 92.0 | +/-15.1% |
| LightGBM + holidays + FX/air | conformal, last 24 errors | 72.5 | 91.0 | +/-14.9% |

- Before COVID the conformal intervals are close to nominal (83.1% and
  96.1% for the champion).
- After reopening they **under-cover**: 72.5% and 91.0% for the
  champion. The calibration errors come from a calmer period. SARIMA's own Gaussian intervals
  do reach 90.0% and 96.5%, but only by being about
  +/-37.2% wide at the 80% level against +/-14.9%.
- Under `asis` the calibration pool contains the COVID errors and the champion's median 80%
  half-width becomes +/-330%, which is useless.

Champion coverage by target year (rolling calibration):

| target year | forecasts | 80% nominal | 95% nominal |
|---|---|---|---|
| 2023 | 720 | 61.4 | 82.4 |
| 2024 | 2,256 | 65.6 | 86.1 |
| 2025 | 2,304 | 78.1 | 94.4 |
| 2026 | 1,728 | 78.7 | 96.3 |

Coverage recovers from 61.4% to 78.7% at the 80% level as post-reopening
errors fill the calibration window. Intervals issued today should be read with that history.

## 4. Latest forecast

Artifact `lgbm_full_202609`, trained on data to 2026-09.

| month | forecast | 80% interval | 95% interval |
|---|---|---|---|
| 2026-10 | 1,296,431 | 1,166,177 - 1,441,232 | 1,118,465 - 1,502,713 |
| 2026-11 | 1,247,392 | 1,097,837 - 1,417,321 | 1,078,107 - 1,443,258 |
| 2026-12 | 1,388,248 | 1,259,678 - 1,529,940 | 1,166,187 - 1,652,593 |
| 2027-01 | 1,436,803 | 1,314,617 - 1,570,345 | 1,191,435 - 1,732,703 |
| 2027-02 | 1,361,708 | 1,236,441 - 1,499,665 | 1,158,264 - 1,600,885 |
| 2027-03 | 1,416,831 | 1,280,263 - 1,567,967 | 1,246,715 - 1,610,158 |
| 2027-04 | 1,379,312 | 1,228,884 - 1,548,154 | 1,179,988 - 1,612,307 |
| 2027-05 | 1,327,677 | 1,172,604 - 1,503,257 | 1,125,594 - 1,566,039 |
| 2027-06 | 1,298,737 | 1,161,453 - 1,452,248 | 1,083,843 - 1,556,238 |
| 2027-07 | 1,666,902 | 1,462,415 - 1,899,983 | 1,398,114 - 1,987,366 |
| 2027-08 | 1,600,848 | 1,402,823 - 1,826,827 | 1,295,749 - 1,977,786 |
| 2027-09 | 1,320,802 | 1,157,438 - 1,507,225 | 1,033,155 - 1,688,536 |

Sum over 2026-10 to 2027-09: 16,741,691 arrivals, +0.3% against the
latest 12 published months. All 16 series are in `results/forecast_latest.csv`.

![forecast](results/fig_forecast_total.png)

## 5. Segmentation and one business question

### 5.1 Markets by seasonality and recovery

29 markets with at least 50,000 arrivals in 2019. Each market's
seasonal shape is its arrivals per day by calendar month relative to the year's mean, averaged
over 2015-2019; Ward clustering on those 12 numbers, with the number of clusters chosen by
silhouette.

| cluster | markets | peak months | trough months | median recovery vs 2019 |
|---|---|---|---|---|
| 1 | Brunei Darussalam, Indonesia, Malaysia, Myanmar, Philippines, Thailand, Vietnam, Bangladesh, India, Sri Lanka, USA, Australia, New Zealand | Dec, Jul | Feb, Jan | 82.5% |
| 2 | China, Hong Kong SAR, Taiwan, Japan, South Korea, United Arab Emirates, France, Italy, Netherlands, Spain | Aug, Jul | Jun, May | 91.2% |
| 3 | Canada, Germany, Russian Federation, Sweden, Switzerland, United Kingdom | Jan, Feb | Jun, May | 91.1% |

The structure is weak: silhouette 0.27 at k=3; refitting with one year left
out gives adjusted Rand indices from 0.79 to 1.00 against the full fit. The
clusters are a reading aid, not market types.

Recovery, latest 12 months (2025-10 to 2026-09) against calendar 2019: total arrivals at
87.3%, 9 of 29 markets above their 2019 level.

| market | 2019 arrivals | latest 12 months | vs 2019 | first 3 months at 90% of 2019 (last month) |
|---|---|---|---|---|
| China | 3,627,120 | 3,219,207 | 88.8% | 2024-07 |
| Indonesia | 3,110,626 | 2,259,296 | 72.6% | 2024-03 |
| India | 1,417,993 | 1,152,458 | 81.3% | 2025-04 |
| Malaysia | 1,220,730 | 1,277,370 | 104.6% | 2023-03 |
| Australia | 1,143,336 | 1,274,269 | 111.5% | 2023-03 |
| Japan | 884,308 | 668,442 | 75.6% | not yet |
| Philippines | 829,325 | 684,052 | 82.5% | 2023-08 |
| USA | 729,409 | 725,184 | 99.4% | 2023-07 |

The last column is the first month in which the latest three months together reached 90% of the
same three months of 2019. It need not last: Eid and Chinese New Year fall in different months
each year, and Indonesia passed it once and is well below it over the latest 12 months.

### 5.2 Which markets carry visitor days in the low months?

Low months are the four calendar months with the fewest total visitor days per day over
2013-2019: **Mar, Sep, Oct, Nov** (index 0.89 at the lowest against 1.14 at the
peak; 2024-2025 gives the same four months).

Measured part: STB's 2013-2015 table of visitor days for 21 markets
(89.2% of total visitor days). Estimated part: recent arrivals times each market's
2013-2015 length of stay for that calendar month.

| market | share of low-month visitor days 2013-15 (measured) | share in other months | over-index | estimated share, latest 24 months | estimated over-index |
|---|---|---|---|---|---|
| Indonesia | 14.1% | 15.2% | 0.92 | 10.7% | 1.01 |
| China | 12.8% | 13.7% | 0.93 | 16.3% | 0.83 |
| India | 11.2% | 11.3% | 0.99 | 13.0% | 1.07 |
| Philippines | 7.3% | 7.5% | 0.97 | 6.8% | 0.97 |
| Australia | 6.3% | 5.9% | 1.06 | 6.5% | 1.08 |
| Malaysia | 4.9% | 4.6% | 1.06 | 4.8% | 1.20 |
| Japan | 4.3% | 3.6% | 1.21 | 3.1% | 1.28 |
| Vietnam | 4.3% | 4.6% | 0.93 | 3.2% | 0.94 |

- **Volume.** Indonesia, China, India supplied 38.0% of low-month visitor days in 2013-2015.
- **Over-indexing** (larger share in low months than in other months, among markets with at
  least 3% share): Japan (1.21), United Kingdom (1.21), Thailand (1.14). Under-indexing: Indonesia (0.92), China (0.93), Vietnam (0.93).
- **How far to trust the estimate.** The fixed-length-of-stay estimate overstates published
  total visitor days by a factor of 1.07 on average over 2024-10 to 2026-09 (monthly range
  1.01 to 1.14). Shares are less sensitive to that than levels, but the
  recent columns are an estimate, and I found no public market-level table after 2015.

The same two tables are produced by SQL (`sql/`, SQLite) and checked against pandas in
`tests/test_sql.py`.

## 6. Operationalisation

```bash
python -m sva.cli retrain --cutoff 2026-09             # fit, write models/<model>_<cutoff>/
python -m sva.cli score --artifact models/lgbm_full_202609    # 12 months ahead, no refit
python -m sva.cli monitor --artifact models/lgbm_full_202609  # exit code 2 on alarm
```

An artifact holds the model, its metadata (training cut-off, data fingerprint, library
versions, feature list), interval radii, and the monitor's performance threshold. Scoring an
artifact against newer data never refits it.

### Drift monitor and its backtest

Two checks, replayed month by month from 2015-01 for the champion's one-month-ahead
forecasts, with thresholds set from data before that month:

| check | rule | alarms in the 61 months before the break | first alarm from 2020-02 |
|---|---|---|---|
| performance | 3-month mean absolute log error above reference mean + 3 sd | 0 | 2020-02 |
| data, out-of-band share | more than 25% of series have an input outside the trailing 36-month 99% band | 0 | 2020-02 |
| data, PSI > 0.25 vs fixed reference | textbook rule, for comparison | 59 | 2020-02 |

- Both working checks fire on the February 2020 data (performance metric 0.909
  against a threshold of 0.108; 93.8% of series out of band against a
  pre-break maximum of 14.3%). Neither is early: monthly data cannot show a
  break before the month is published.
- **The textbook PSI rule failed**: it alarmed in 59 of 61
  quiet months (median PSI 1.01), because six months of 16 series is too few
  points for ten bins and growth rates drift slowly. It is reported and not used.
- The 25% threshold of the out-of-band rule was chosen after seeing this backtest,
  so its zero false alarms are in-sample.
- Data-check alarms after the masked months: 2022-04, 2022-05, 2022-06, 2026-04. This replay uses inputs
  built from the series as published. The artifact and `sva.cli monitor` mask the COVID months; on
  those inputs the alarms are 2022-05, 2022-06, 2022-07, 2023-04, 2024-06, 2026-04.
- Under the `asis` policy the performance alarm never clears (last alarm 2026-09).
  Under `mask`, with the pre-COVID threshold kept, 11 of 40 months from
  2023-06 still alarm: post-reopening errors are higher than 2013-2014 errors, and
  the threshold has to be re-based at retraining (the artifacts do this).

![monitor](results/fig_monitor_backtest.png)

### Does monthly retraining help?

Train once at 2025-09, then score the next 12 months with the frozen artifact:
mean absolute log error 0.085 frozen vs 0.087 with monthly retraining
(frozen better in 10 of 12 months; 0 performance alarms
against a threshold of 0.164). Over this year monthly retraining bought nothing measurable.

## 7. Context from the other tables

Latest 12 months against 2019: arrivals 16,689,089 vs 19,116,016; visitor days
56,891,789 vs 64,096,776 (88.8%); average length of stay 3.41 vs 3.36 days;
gazetted-hotel occupancy 82.5% vs 86.9%; average room rate S$277 vs
S$221. Tourism receipts over 2025-07 to 2026-06: S$32,704 million against
S$27,689 million in 2019, i.e. S$567 vs S$432 per visitor day in
nominal dollars. Year-on-year growth in visitor days and in hotel gross lettings correlate at
0.78 over 2009-2019. These are descriptive; nothing here is modelled.

## 8. Tests

`python -m pytest` runs 63 tests: hand-computed metric values, parsing, the holiday
table against MOM's published dates, leakage tests (changing every value after an origin must
not change any feature row or any forecast made at that origin, for every model), interval
and monitor behaviour on synthetic series, SQL against pandas, the CLI end to end, and the
text of this README against `results/`, whose accuracy tables are recomputed from the forecasts.

Mutation check (`scripts/mutation_test.py`, recorded in `results/mutation_report.json`):
8 of 8 deliberate faults made at least one test fail, including a feature
that reads next month's value and a training filter that lets future targets in. Each fault is
applied to a temporary copy of the repository, the suite is run, and the file is restored and
its hash checked.

| fault introduced | leak? | caught | first failing test |
|---|---|---|---|
| a lag feature reads next month's value instead of last month's | yes | yes | `tests/test_leakage.py::test_feature_rows_do_not_change_when_the_future_changes` |
| LightGBM training rows filtered on origin, so targets after the forecast origin get in | yes | yes | `tests/test_leakage.py::test_forecasts_at_an_origin_do_not_change_when_the_future_changes[asis]` |
| interval radius computed from all errors, including ones not yet published | yes | yes | `tests/test_leakage.py::test_interval_radius_uses_only_errors_published_at_the_origin` |
| COVID mask ends a month early | no | yes | `tests/test_models.py::test_apply_mask_blanks_exactly_the_covid_months` |
| conformal quantile without the (n+1) correction | no | yes | `tests/test_metrics.py::test_conformal_quantile_hand` |
| MASE denominator uses the naive (lag-1) error instead of the seasonal-naive one | no | yes | `tests/test_metrics.py::test_mase_hand` |
| performance-monitor threshold at mean + 2 sd instead of mean + 3 sd | no | yes | `tests/test_evaluation_monitor.py::test_performance_threshold_hand` |
| pre-COVID evaluation window lets in forecasts whose target is a closed-border month | no | yes | `tests/test_evaluation_monitor.py::test_windows_exclude_forecasts_into_and_out_of_covid` |

`.github/workflows/ci.yml` runs the tests on Python 3.11 with the pinned `requirements.txt` and
checks that the documents re-render byte for byte from `results/`.

## 9. Limits

- One snapshot of revised official statistics; real-time vintages are not available, so the
  backtest uses final figures and ignores the publication lag of about a month.
- 42 post-reopening origins is a small sample; rankings there are provisional.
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
