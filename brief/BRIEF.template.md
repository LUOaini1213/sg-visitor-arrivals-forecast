# Visitor arrivals outlook and what the model can and cannot tell you

*One-page brief for a non-technical reader. Personal project on public data; not affiliated
with the Singapore Tourism Board. Every number is generated from `results/`
(data to {{last_month}}).*

## The outlook

- **Next month ({{fc_next_month}}):** about {{fc_next}} visitor arrivals; 4 times in 5 the outcome
  should fall between {{fc_next_lo80}} and {{fc_next_hi80}}.
- **Next 12 months ({{fc_first_month}} to {{fc_last_month}}):** about {{fc_total_12m}} arrivals,
  {{fc_total_vs_last12}}% against the latest 12 published months.
- **Where we are:** the latest 12 months stand at {{recovery_total}}% of 2019 arrivals and
  {{vd_recovery}}% of 2019 visitor days; {{n_above_2019}} of the {{seg_n_markets}} larger markets are above
  their 2019 level.

## How much to trust it

- On recent data the forecast for total arrivals has been off by about
  {{post_mask_champ_mape_total}}% on average across horizons of 1 to 12 months, and by about
  {{post_mask_champ_mape_markets}}% for an individual market.
- The stated ranges have been **too narrow** since reopening: the "4 in 5" range held
  {{cov_post_champ_roll_80}}% of the time, not 80%. It has improved year by year
  ({{cov80_first_year}}% for {{post_first_year}} targets, {{cov80_last_year}}% for {{post_last_year}}).
  Treat the range as a floor on the uncertainty.
- The machine-learning model is **not clearly better** than a simple rule (recent level times
  the usual seasonal pattern). The difference between them is within noise, and on forecasts
  made since {{sens_last_origin}} the lowest error belongs to another model ({{sens_last_best}}). The simple rule is
  easier to explain and would be a defensible choice.
- A forecast like this cannot foresee a border closure, a new air route or a visa change. The
  monitor would have flagged the 2020 break on the first affected month of data
  ({{mon_perf_first}}), not before it.

## Low months: who is here when it is quiet

- The quiet months are **{{low_months}}** (before COVID and again in 2024-2025).
- In the last period with published market detail (2013-2015), {{low_top3}} together supplied
  {{low_top3_share}}% of visitor days in those months.
- Markets that lean towards the quiet months, relative to the rest of their year:
  {{low_over_markets}}. Markets that lean away: {{low_under_markets}}.
- I found no public table of visitor days by market after 2015. The recent picture in the
  technical report is an estimate that overstates total visitor days by a factor of about
  {{est_ratio_mean}}; it supports "which markets", not "how many nights".

## What I would ask for next

1. Visitor days by market for recent years, to replace the estimate.
2. Forward flight-seat capacity by origin: the one leading indicator this model lacks.
3. A decision on the simple rule versus the machine-learning model, given they perform alike.
