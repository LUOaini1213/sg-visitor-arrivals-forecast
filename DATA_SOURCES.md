# Data sources, licences and provenance

All data is public and was downloaded from [data.gov.sg](https://data.gov.sg) through its
public dataset API (no account, no API key) by `scripts/fetch_data.py`. The snapshot is
committed under `data/raw/` so that results can be reproduced exactly; `data/raw/provenance.json`
holds the machine-readable version of the table below, and each `<name>.meta.json` is the
dataset metadata returned by the API (column metadata removed).

**Licence.** Every dataset below is published under the
[Singapore Open Data Licence v1.0](https://data.gov.sg/open-data-licence), which permits use,
copying, adaptation and redistribution with attribution. Attribution: contains information from
the datasets listed below, accessed from data.gov.sg on the dates in `provenance.json`, made
available under the terms of the Singapore Open Data Licence version 1.0. The licence does not
imply any endorsement by the agencies. This repository is a personal project and is not
affiliated with the Singapore Tourism Board, the Department of Statistics or any other agency.

| file | dataset | last updated | bytes | SHA-256 |
|---|---|---|---|---|
| `arrivals_by_residence.csv` | [International Visitor Arrivals By Place Of Residence, Monthly](https://data.gov.sg/datasets/d_d1c33009b674dcf70b8e8c790b793f28/view) | 2026-11-10 | 76,102 | `3d8d498dce66a70722c883a6cfa5b2552e27dfd0fac849d5c152bae9b22a4202` |
| `arrivals_by_length_of_stay.csv` | [International Visitor Arrivals By Length Of Stay, Monthly](https://data.gov.sg/datasets/d_f8e030e3a0fabf9cf51ee944fe70b9d1/view) | 2026-11-09 | 23,374 | `8497c00de9b0b6c6598ff6543d80d6552c378ab2004271d84113e0bd1593ed21` |
| `visitor_days.csv` | [Number Of Visitor Days, (At End Of Period), Monthly](https://data.gov.sg/datasets/d_f1fa8e1ffdda0912360f820af84c2b9e/view) | 2026-11-13 | 3,602 | `4a3bdb910528a1d8ecbbcde237691b16f5d826dda2f4be386ff7e1c8d7363314` |
| `hotel_statistics.csv` | [Hotel Statistics, Monthly](https://data.gov.sg/datasets/d_8e62605f0c1c948702b6ea0fe45242d3/view) | 2026-11-10 | 17,049 | `1c66fdf7e8b49fafeb1287b010fd8a40bc3aa521e44a0800d7d33e623021d6a3` |
| `tourism_receipts_ytd.csv` | [Tourism Receipts By Major Components (Year-To-Date), Quarterly](https://data.gov.sg/datasets/d_248d4c6574b5ac87cd31851ed3f697d6/view) | 2026-11-10 | 2,838 | `7349ab0871f70691d8e19465c717e8967aa0ab32b770f5a52adbd9489dcc833a` |
| `changi_air_traffic.csv` | [Civil Aircraft Arrivals And Departures, Passengers, Air Cargo Tonnage And Mail - Changi Airport, Monthly](https://data.gov.sg/datasets/d_98e2567a033e812081b78aabe250fc13/view) | 2026-11-08 | 46,098 | `527f021d38acc20901132ddf58cbf4a339272e0519f6623d8577735f2ceebf06` |
| `exchange_rates_monthly_avg.csv` | [Exchange Rates (Average For Period), Monthly](https://data.gov.sg/datasets/d_b2b7ffe00aaec3936ed379369fdf531b/view) | 2026-11-10 | 46,885 | `5de23702bab22872c34d8689b3036373df4bcd6e48ef5eee8ba9103af6ac1ec1` |
| `sg_public_holidays.csv` | [Singapore Public Holidays (consolidated)](https://data.gov.sg/datasets/d_8ef23381f9417e4d4254ee8b4dcdb176/view) | 2026-07-03 | 3,549 | `35e469d2c46642b19e5b17d48348aa5bb00b82aeca6557135e68f2fcd4eb9d5d` |
| `stb_visitor_days_by_market_2013_2015.csv` | [Summary Of Characteristics Of IVA From Selected Markets-Visitor Days, Monthly](https://data.gov.sg/datasets/d_476b58e529d631639e4f055fe444de55/view) | 2024-06-06 | 25,236 | `a6d387563d6ceeeded99ad910d75ff60bd7c0a5d0449dc80ad5a7116ca6e56c8` |

Source agencies as stated in the dataset descriptions: Singapore Tourism Board (arrivals,
length of stay, visitor days, hotel statistics, tourism receipts, visitor days by market),
Civil Aviation Authority of Singapore (Changi air traffic), Monetary Authority of Singapore
(exchange rates), Ministry of Manpower (public holidays). The SingStat Table Builder table
each one was adapted from is named in its `.meta.json` description.

## Changes made to the data

- Wide tables are reshaped to one row per month; `na` becomes missing.
- Year-to-date quarterly tourism receipts are differenced into single quarters.
- In the STB 2013-2015 table, `UK` and `South Africa (Rep of)` are renamed to match the
  arrivals table, and the aggregate rows `ASEAN` and `Scandinavia` are dropped.
- Derived results (forecasts, metrics, tables, figures) are in `results/`.

## Not from data.gov.sg

Chinese New Year, Eid al-Fitr and Diwali dates for 2007-2028 are typed into `sva/holidays.py`.
The 2020-2027 entries are checked against the MOM public-holiday table above
(`tests/test_data_holidays.py`, within one day); earlier years are not independently checked.
Easter dates are computed.

## Notes on definitions

- Arrivals exclude Malaysian citizens arriving by land, returning Singapore residents and
  air/sea crew (STB definition of international visitor arrivals).
- The length-of-stay table is compiled from departures; its totals differ from the arrivals
  table in any given month.
- Tourism receipts from 2016 use a revised methodology; the source advises against comparing
  across 2016.
- Hotel statistics cover gazetted hotels only.
