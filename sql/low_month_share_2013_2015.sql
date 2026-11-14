-- Each market's share of visitor days in the low months vs the other months, 2013-2015.
-- Tables: market_visitor_days(month TEXT 'YYYY-MM', market TEXT, vdays REAL)
--         total_visitor_days(month TEXT, vdays REAL)
--         low_months(m INTEGER)            -- calendar months 1..12 flagged as low
WITH flagged AS (
    SELECT t.month,
           t.vdays AS total_vdays,
           CASE WHEN CAST(substr(t.month, 6, 2) AS INTEGER) IN (SELECT m FROM low_months)
                THEN 1 ELSE 0 END AS is_low
    FROM total_visitor_days t
    WHERE t.month IN (SELECT DISTINCT month FROM market_visitor_days)
),
totals AS (
    SELECT is_low, SUM(total_vdays) AS total_vdays FROM flagged GROUP BY is_low
),
by_market AS (
    SELECT v.market, f.is_low, SUM(v.vdays) AS vdays
    FROM market_visitor_days v
    JOIN flagged f USING (month)
    GROUP BY v.market, f.is_low
)
SELECT l.market,
       100.0 * l.vdays / tl.total_vdays AS share_low_pct,
       100.0 * o.vdays / tot.total_vdays AS share_other_pct,
       (l.vdays / tl.total_vdays) / (o.vdays / tot.total_vdays) AS over_index
FROM by_market l
JOIN by_market o ON o.market = l.market AND o.is_low = 0
JOIN totals tl ON tl.is_low = 1
JOIN totals tot ON tot.is_low = 0
WHERE l.is_low = 1
ORDER BY share_low_pct DESC;
