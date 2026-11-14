-- Arrivals in the latest 12 published months as a percentage of calendar 2019, per market.
-- Parameters: none. Tables: arrivals(month TEXT 'YYYY-MM', market TEXT, arrivals REAL).
WITH last12 AS (
    SELECT DISTINCT month FROM arrivals ORDER BY month DESC LIMIT 12
),
recent AS (
    SELECT market, SUM(arrivals) AS arrivals_last12
    FROM arrivals
    WHERE month IN (SELECT month FROM last12)
    GROUP BY market
),
base AS (
    SELECT market, SUM(arrivals) AS arrivals_2019
    FROM arrivals
    WHERE substr(month, 1, 4) = '2019'
    GROUP BY market
)
SELECT b.market,
       b.arrivals_2019,
       r.arrivals_last12,
       100.0 * r.arrivals_last12 / b.arrivals_2019 AS recovery_pct
FROM base b
JOIN recent r USING (market)
ORDER BY b.market;
