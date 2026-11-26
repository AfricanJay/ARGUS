/* ARGUS Phase 17: shared interactive Tableau data source.
   This creates new reporting objects; existing executive_* tables are untouched.
   Run in argus_db using PostgreSQL 18.
*/

CREATE SCHEMA IF NOT EXISTS argus_bi;

/* Validate relationship keys before any reporting data is rebuilt. */
DO $checks$
DECLARE n BIGINT;
BEGIN
    SELECT COUNT(*) INTO n FROM (
        SELECT product_id FROM argus.dim_product GROUP BY product_id HAVING COUNT(*) > 1
    ) x;
    IF n > 0 THEN
        RAISE EXCEPTION 'dim_product contains % duplicate product IDs; join would multiply revenue', n;
    END IF;

    SELECT COUNT(*) INTO n FROM (
        SELECT household_key FROM argus.v_customer_segments
        GROUP BY household_key HAVING COUNT(*) > 1
    ) x;
    IF n > 0 THEN
        RAISE EXCEPTION 'v_customer_segments contains % duplicate household keys', n;
    END IF;
END
$checks$;

/* Build household attributes once, at one row per household.
   Engagement compares the last four observed weeks against the previous four.
   Value tiers and Top 20% membership use full-history revenue.
*/
DROP TABLE IF EXISTS argus_bi.tableau_household_attributes;
CREATE TABLE argus_bi.tableau_household_attributes AS
WITH bounds AS (
    SELECT MAX(week_no) AS max_week FROM argus.fact_transactions
),
household_base AS (
    SELECT
        t.household_key,
        SUM(t.sales_value) AS historical_revenue,
        COUNT(DISTINCT t.basket_id) AS historical_baskets,
        COUNT(DISTINCT t.basket_id) FILTER (
            WHERE t.week_no BETWEEN b.max_week - 3 AND b.max_week
        ) AS latest_4w_baskets,
        COUNT(DISTINCT t.basket_id) FILTER (
            WHERE t.week_no BETWEEN b.max_week - 7 AND b.max_week - 4
        ) AS previous_4w_baskets
    FROM argus.fact_transactions t
    CROSS JOIN bounds b
    GROUP BY t.household_key
),
ranked AS (
    SELECT h.*,
           ROW_NUMBER() OVER (ORDER BY historical_revenue DESC, household_key) AS spend_rank,
           COUNT(*) OVER () AS household_total
    FROM household_base h
)
SELECT
    h.household_key,
    COALESCE(NULLIF(BTRIM(s.customer_segment), ''), 'Unclassified') AS customer_segment,
    h.historical_revenue,
    h.historical_baskets,
    h.latest_4w_baskets,
    h.previous_4w_baskets,
    CASE
        WHEN h.latest_4w_baskets = 0 THEN 'Recently Inactive'
        WHEN h.latest_4w_baskets > h.previous_4w_baskets THEN 'Increasing'
        WHEN h.latest_4w_baskets < h.previous_4w_baskets THEN 'Declining'
        ELSE 'Stable'
    END AS engagement_status,
    h.spend_rank,
    h.household_total,
    (h.spend_rank <= CEIL(h.household_total * 0.20)) AS is_historical_top_20pct,
    CASE
        WHEN h.spend_rank <= CEIL(h.household_total * 0.10) THEN 'Top 10%'
        WHEN h.spend_rank <= CEIL(h.household_total * 0.30) THEN 'Next 20%'
        WHEN h.spend_rank <= CEIL(h.household_total * 0.60) THEN 'Middle 30%'
        ELSE 'Bottom 40%'
    END AS historical_value_tier
FROM ranked h
LEFT JOIN argus.v_customer_segments s
    ON s.household_key = h.household_key;

ALTER TABLE argus_bi.tableau_household_attributes
    ADD PRIMARY KEY (household_key);

/* One row per original transaction line, enriched with product and household labels.
   Do not aggregate: Tableau needs basket/household IDs for correct COUNTD metrics.
*/
DROP TABLE IF EXISTS argus_bi.tableau_dashboard_lines;
CREATE TABLE argus_bi.tableau_dashboard_lines AS
SELECT
    t.week_no,
    t.day,
    t.basket_id,
    t.household_key,
    t.product_id,
    t.sales_value,
    t.quantity_adjusted,
    COALESCE(NULLIF(BTRIM(p.department), ''), 'Unknown') AS department,
    COALESCE(NULLIF(BTRIM(p.commodity_desc), ''), 'Unclassified') AS commodity_desc,
    COALESCE(NULLIF(BTRIM(p.sub_commodity_desc), ''), 'Unclassified') AS sub_commodity_desc,
    INITCAP(COALESCE(NULLIF(BTRIM(p.commodity_desc), ''), 'Unclassified'))
        || ' | ' ||
    INITCAP(COALESCE(NULLIF(BTRIM(p.sub_commodity_desc), ''), 'Unclassified'))
        AS product_group,
    CONCAT('Product ', t.product_id) AS product_id_label,
    COALESCE(t.is_gasoline, FALSE) AS is_gasoline,
    h.customer_segment,
    h.engagement_status,
    h.historical_value_tier,
    h.is_historical_top_20pct,
    h.historical_baskets,
    h.historical_revenue,
    ((t.week_no - 1) / 4 + 1) AS reporting_4week_period,
    ((t.week_no - 1) / 13 + 1) AS reporting_13week_period
FROM argus.fact_transactions t
LEFT JOIN argus.dim_product p ON p.product_id = t.product_id
LEFT JOIN argus_bi.tableau_household_attributes h
    ON h.household_key = t.household_key;

CREATE INDEX tableau_dashboard_lines_week_idx
    ON argus_bi.tableau_dashboard_lines (week_no);
CREATE INDEX tableau_dashboard_lines_department_idx
    ON argus_bi.tableau_dashboard_lines (department);
CREATE INDEX tableau_dashboard_lines_household_idx
    ON argus_bi.tableau_dashboard_lines (household_key);
CREATE INDEX tableau_dashboard_lines_product_idx
    ON argus_bi.tableau_dashboard_lines (product_id);
ANALYZE argus_bi.tableau_dashboard_lines;

/* Baseline: compare original and reporting data; abort if totals change. */
DO $validation$
DECLARE
    source_lines BIGINT; output_lines BIGINT;
    source_baskets BIGINT; output_baskets BIGINT;
    source_households BIGINT; output_households BIGINT;
    source_revenue NUMERIC; output_revenue NUMERIC;
BEGIN
    SELECT COUNT(*), COUNT(DISTINCT basket_id), COUNT(DISTINCT household_key), SUM(sales_value)
    INTO source_lines, source_baskets, source_households, source_revenue
    FROM argus.fact_transactions;
    SELECT COUNT(*), COUNT(DISTINCT basket_id), COUNT(DISTINCT household_key), SUM(sales_value)
    INTO output_lines, output_baskets, output_households, output_revenue
    FROM argus_bi.tableau_dashboard_lines;
    IF (source_lines, source_baskets, source_households) IS DISTINCT FROM
       (output_lines, output_baskets, output_households)
       OR ABS(source_revenue - output_revenue) > 0.01 THEN
        RAISE EXCEPTION 'Source/reporting reconciliation failed: lines %/%, baskets %/%, households %/%, revenue %/%',
            source_lines, output_lines, source_baskets, output_baskets,
            source_households, output_households, source_revenue, output_revenue;
    END IF;
    RAISE NOTICE 'PASS: % lines, % baskets, % households, revenue %',
        output_lines, output_baskets, output_households, output_revenue;
END
$validation$;

/* Summary checks, including original full-history customer classifications. */
SELECT
    COUNT(*) AS transaction_lines,
    COUNT(DISTINCT basket_id) AS total_baskets,
    COUNT(DISTINCT household_key) AS total_households,
    COUNT(DISTINCT week_no) AS observed_weeks,
    ROUND(SUM(sales_value)::numeric, 2) AS total_revenue
FROM argus_bi.tableau_dashboard_lines;

SELECT
    engagement_status,
    COUNT(*) AS households
FROM argus_bi.tableau_household_attributes
GROUP BY engagement_status
ORDER BY engagement_status;

SELECT
    ROUND(100.0 * COUNT(*) FILTER (WHERE historical_baskets >= 2)
        / NULLIF(COUNT(*), 0), 2) AS historical_repeat_purchase_rate_pct,
    ROUND(100.0 * SUM(historical_revenue) FILTER (WHERE is_historical_top_20pct)
        / NULLIF(SUM(historical_revenue), 0), 2) AS historical_top_20pct_revenue_share_pct
FROM argus_bi.tableau_household_attributes;

SELECT
    column_name
FROM information_schema.columns
WHERE table_schema = 'argus_bi'
  AND table_name = 'tableau_dashboard_lines'
ORDER BY ordinal_position;

\copy (SELECT * FROM argus_bi.tableau_interactive) TO 'C:/Users/admin/Documents/ARGUS/reports/tableau/data/tableau_main.csv' WITH (FORMAT CSV, HEADER TRUE);