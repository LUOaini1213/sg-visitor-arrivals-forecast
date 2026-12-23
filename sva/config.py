"""Paths, dataset registry and protocol constants (single source of truth)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SVA_RAW_DIR", ROOT / "data" / "raw"))
RESULTS = Path(os.environ.get("SVA_RESULTS_DIR", ROOT / "results"))
MODELS = Path(os.environ.get("SVA_MODEL_DIR", ROOT / "models"))

LICENCE_NAME = "Singapore Open Data Licence v1.0"
LICENCE_URL = "https://data.gov.sg/open-data-licence"
API_META = "https://api-production.data.gov.sg/v2/public/api/datasets/{id}/metadata"
API_POLL = "https://api-open.data.gov.sg/v1/public/api/datasets/{id}/poll-download"
PAGE_URL = "https://data.gov.sg/datasets/{id}/view"

# key -> data.gov.sg dataset id. SingStat / MOM / STB tables published on data.gov.sg.
DATASETS = {
    "arrivals_by_residence": "d_d1c33009b674dcf70b8e8c790b793f28",
    "arrivals_by_length_of_stay": "d_f8e030e3a0fabf9cf51ee944fe70b9d1",
    "visitor_days": "d_f1fa8e1ffdda0912360f820af84c2b9e",
    "hotel_statistics": "d_8e62605f0c1c948702b6ea0fe45242d3",
    "tourism_receipts_ytd": "d_248d4c6574b5ac87cd31851ed3f697d6",
    "changi_air_traffic": "d_98e2567a033e812081b78aabe250fc13",
    "exchange_rates_monthly_avg": "d_b2b7ffe00aaec3936ed379369fdf531b",
    "sg_public_holidays": "d_8ef23381f9417e4d4254ee8b4dcdb176",
    # STB table on data.gov.sg, 2013-2015 only: the one public table with visitor days by market
    "stb_visitor_days_by_market_2013_2015": "d_476b58e529d631639e4f055fe444de55",
}

# ---- protocol constants -------------------------------------------------------------------
SEASON = 12
HORIZONS = list(range(1, 13))
REPORT_HORIZONS = [1, 3, 6, 12]
N_MARKETS = 15                      # top individual markets by 2019 arrivals, plus "Total"
# COVID structural break. Border measures started biting in Feb 2020 (Jan 2020 arrivals were
# still above Jan 2019); quarantine-free entry for all vaccinated travellers (Vaccinated
# Travel Framework) started on 1 Apr 2022.
COVID_START = "2020-02"             # first masked month
COVID_END = "2022-03"               # last masked month
FIRST_ORIGIN = "2012-12"            # burn-in origins (interval calibration only) start here
PRE_EVAL_START = "2014-12"          # pre-COVID evaluation: origins PRE_EVAL_START..2019-12,
PRE_LAST_TARGET = "2020-01"         #   targets up to PRE_LAST_TARGET
POST_EVAL_START = "2023-03"         # post-reopening evaluation: origins from 12 months after reopening
SENSITIVITY_ORIGINS = ["2023-03", "2023-09", "2024-03", "2024-09", "2025-03"]  # model choice re-checked
INTERVAL_LEVELS = [0.80, 0.95]
MIN_CALIB = 24                      # minimum past residuals before an interval is issued
ROLLING_CALIB = 24                  # "rolling" calibration uses the most recent N residuals
SEED = 20261114

# market -> row label in the MAS exchange-rate table (SGD per unit, or per 100 units)
FX_OF_MARKET = {
    "China": "Renminbi", "Indonesia": "Indonesian Rupiah", "India": "Indian Rupee",
    "Malaysia": "Malaysian Ringgit", "Australia": "Australian Dollar", "Japan": "Japanese Yen",
    "Philippines": "Philippine Peso", "USA": "US Dollar", "South Korea": "Korean Won",
    "United Kingdom": "Sterling Pound", "Thailand": "Thai Baht", "Hong Kong SAR": "Hong Kong Dollar",
    "Taiwan": "New Taiwan Dollar", "Germany": "Euro", "France": "Euro", "Switzerland": "Swiss Franc",
}
