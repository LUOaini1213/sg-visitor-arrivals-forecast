# Visitor arrivals outlook and what the model can and cannot tell you

*One-page brief for a non-technical reader. Personal project on public data; not affiliated
with the Singapore Tourism Board. Every number is generated from `results/`
(data to 2026-09).*

## The outlook

- **Next month (2026-10):** about 1,296,431 visitor arrivals; 4 times in 5 the outcome
  should fall between 1,166,177 and 1,441,232.
- **Next 12 months (2026-10 to 2027-09):** about 16,741,691 arrivals,
  +0.3% against the latest 12 published months.
- **Where we are:** the latest 12 months stand at 87.3% of 2019 arrivals and
  88.8% of 2019 visitor days; 9 of the 29 larger markets are above
  their 2019 level.

## How much to trust it

- On recent data the forecast for total arrivals has been off by about
  6.9% on average across horizons of 1 to 12 months, and by about
  12.0% for an individual market.
- The stated ranges have been **too narrow** since reopening: the "4 in 5" range held
  72.5% of the time, not 80%. It has improved year by year
  (61.4% for 2023 targets, 78.7% for 2026).
  Treat the range as a floor on the uncertainty.
- The machine-learning model is **not clearly better** than a simple rule (recent level times
  the usual seasonal pattern). The difference between them is within noise, and on forecasts
  made since 2025-03 the lowest error belongs to another model (seasonal naive). The simple rule is
  easier to explain and would be a defensible choice.
- A forecast like this cannot foresee a border closure, a new air route or a visa change. The
  monitor would have flagged the 2020 break on the first affected month of data
  (2020-02), not before it.

## Low months: who is here when it is quiet

- The quiet months are **Mar, Sep, Oct, Nov** (before COVID and again in 2024-2025).
- In the last period with published market detail (2013-2015), Indonesia, China, India together supplied
  38.0% of visitor days in those months.
- Markets that lean towards the quiet months, relative to the rest of their year:
  Japan (1.21), United Kingdom (1.21), Thailand (1.14). Markets that lean away: Indonesia (0.92), China (0.93), Vietnam (0.93).
- I found no public table of visitor days by market after 2015. The recent picture in the
  technical report is an estimate that overstates total visitor days by a factor of about
  1.07; it supports "which markets", not "how many nights".

## What I would ask for next

1. Visitor days by market for recent years, to replace the estimate.
2. Forward flight-seat capacity by origin: the one leading indicator this model lacks.
3. A decision on the simple rule versus the machine-learning model, given they perform alike.
