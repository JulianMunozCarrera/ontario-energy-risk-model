-- Queries for a Databricks AI/BI dashboard. Make one dataset from each.

-- 1. Line chart: the range, the middle guess and real demand
SELECT start, low_weather AS low, middle_weather AS middle, high_weather AS high, real
FROM forecast_2025
ORDER BY start;

-- 2. One number: how often the range held
SELECT round(100 * avg(CASE WHEN real BETWEEN low_weather AND high_weather THEN 1 ELSE 0 END), 1)
         AS percent_inside
FROM forecast_2025;

-- 3. Table: the worst days
SELECT date(start) AS day,
       round(avg(abs(real - middle_weather))) AS average_miss_mw,
       round(min(temp), 1) AS coldest,
       round(max(temp), 1) AS hottest
FROM forecast_2025
GROUP BY date(start)
ORDER BY average_miss_mw DESC
LIMIT 10;
