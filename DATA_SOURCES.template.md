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

{{table_sources}}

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
