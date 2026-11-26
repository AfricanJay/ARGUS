
/*
STEP 9.1 — BASKET-LEVEL ANALYTICAL VIEW

Objective:
Convert product-level transaction records into basket-level records.

Each basket may contain multiple products, so analyzing
individual transaction rows as shopping trips would produce
incorrect basket counts and average basket values.

This view calculates:
- Total revenue per basket
- Number of product lines and distinct products
- Non-gasoline quantities
- Gasoline purchase indicators
- Coupon discount indicators

- creating a view to enable quick reuse
*/

CREATE OR REPLACE VIEW argus.v_basket_summary AS
SELECT
    basket_id,
    household_key,
    day,
    week_no,
    store_id,
    COUNT(*) AS line_item_count,
    COUNT(DISTINCT product_id) AS distinct_products,
    SUM(sales_value) AS basket_revenue,

    COALESCE(
        SUM(quantity_adjusted) FILTER (
            WHERE is_gasoline = FALSE
        ), 0
    ) AS non_gasoline_units,

    BOOL_OR(COALESCE(is_gasoline, FALSE))
        AS contains_gasoline,

    BOOL_OR(
        COALESCE(coupon_disc, 0) <> 0
        OR COALESCE(coupon_match_disc, 0) <> 0
    ) AS has_coupon_discount

FROM argus.fact_transactions
GROUP BY
    basket_id,
    household_key,
    day,
    week_no,
    store_id;


/*
STEP 9.2 — EXECUTIVE RETAIL KPIs

Objective:
Measure overall retail performance using key business metrics.

KPIs:
- Total shopping baskets
- Active households
- Total revenue
- Average basket value
- Revenue per household
- Average product lines per basket

These metrics will form the executive overview dashboard.
*/

SELECT
    COUNT(*) AS total_baskets,
    COUNT(DISTINCT household_key) AS active_households,
    ROUND(SUM(basket_revenue), 2) AS total_revenue,
    ROUND(AVG(basket_revenue), 2) AS avg_basket_value,

    ROUND(
        SUM(basket_revenue)
        / NULLIF(COUNT(DISTINCT household_key), 0),
        2
    ) AS revenue_per_household,

    ROUND(AVG(line_item_count), 2)
        AS avg_line_items_per_basket

FROM argus.v_basket_summary;


/*
STEP 9.3 — WEEKLY RETAIL PERFORMANCE

Objective:
Aggregate retail activity by week to identify trends,
fluctuations, and changes in customer activity.

The resulting view will also serve as the foundation
for time-series forecasting in later project phases.
*/

CREATE OR REPLACE VIEW argus.v_weekly_performance AS
SELECT
    week_no,
    COUNT(*) AS total_baskets,
    COUNT(DISTINCT household_key) AS active_households,
    ROUND(SUM(basket_revenue), 2) AS weekly_revenue,
    ROUND(AVG(basket_revenue), 2) AS avg_basket_value

FROM argus.v_basket_summary
GROUP BY week_no;


/*
STEP 9.4 — WEEK-OVER-WEEK REVENUE GROWTH

Objective:
Calculate the percentage increase or decrease in
revenue compared with the previous week.

LAG() retrieves the previous week's revenue.

The first week will have NULL growth because no
previous observation exists.
*/

WITH weekly_growth AS (
    SELECT
        week_no,
        weekly_revenue,

        LAG(weekly_revenue) OVER (
            ORDER BY week_no
        ) AS previous_week_revenue

    FROM argus.v_weekly_performance
)

SELECT
    week_no,
    weekly_revenue,
    previous_week_revenue,

    ROUND(
        100.0 * (
            weekly_revenue - previous_week_revenue
        ) / NULLIF(previous_week_revenue, 0),
        2
    ) AS wow_growth_pct

FROM weekly_growth
ORDER BY week_no;


/*
STEP 9.5 — FOUR-WEEK MOVING AVERAGE

Objective:
Smooth short-term fluctuations in weekly revenue
to reveal underlying sales trends.

The window includes the current week and up to
three preceding observations.

This technique will later support forecasting
and time-series feature engineering.
*/

SELECT
    week_no,
    weekly_revenue,

    ROUND(
        AVG(weekly_revenue) OVER (
            ORDER BY week_no
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS moving_avg_4_weeks

FROM argus.v_weekly_performance
ORDER BY week_no;


/*
STEP 9.6 — DEPARTMENT REVENUE PERFORMANCE

Objective:
Identify which retail departments generate the most
revenue and determine each department's contribution
to overall sales.

Joining the product dimension is safe because each
product_id uniquely identifies one product record.

Revenue contribution percentages help identify
departments that dominate overall business performance.
*/

WITH department_sales AS (
    SELECT
        p.department,
        SUM(t.sales_value) AS revenue,
        COUNT(*) AS transaction_lines,
        COUNT(DISTINCT t.basket_id) AS baskets,
        COUNT(DISTINCT t.product_id) AS products_sold

    FROM argus.fact_transactions t
    JOIN argus.dim_product p
        ON t.product_id = p.product_id

    GROUP BY p.department
)

SELECT
    department,
    ROUND(revenue, 2) AS revenue,
    transaction_lines,
    baskets,
    products_sold,

    ROUND(
        100.0 * revenue
        / NULLIF(SUM(revenue) OVER (), 0),
        2
    ) AS revenue_share_pct

FROM department_sales
ORDER BY revenue DESC;


/*
STEP 9.7 — TOP 20 REVENUE-GENERATING PRODUCTS

Objective:
Identify the products generating the highest sales.

DENSE_RANK() assigns revenue rankings without
skipping rank numbers after ties.

The analysis can support product prioritization,
merchandising, and inventory decisions.
*/

WITH product_sales AS (
    SELECT
        t.product_id,
        p.department,
        p.commodity_desc,
        p.brand,
        SUM(t.sales_value) AS revenue,
        COUNT(DISTINCT t.basket_id) AS baskets

    FROM argus.fact_transactions t
    JOIN argus.dim_product p
        ON t.product_id = p.product_id

    GROUP BY
        t.product_id,
        p.department,
        p.commodity_desc,
        p.brand
),

ranked_products AS (
    SELECT
        *,
        DENSE_RANK() OVER (
            ORDER BY revenue DESC
        ) AS revenue_rank
    FROM product_sales
)

SELECT
    *,
    ROUND(revenue, 2) AS revenue_rounded

FROM ranked_products
ORDER BY revenue_rank, product_id
LIMIT 20;


/*
STEP 9.8 — HOUSEHOLD PURCHASING BEHAVIOR

Objective:
Measure purchasing frequency, spending levels,
shopping activity, and average basket values
for individual households.

These metrics will support customer segmentation,
RFM analysis, and predictive customer modeling.
*/

CREATE OR REPLACE VIEW argus.v_household_behavior AS
SELECT
    household_key,
    COUNT(*) AS total_baskets,
    ROUND(SUM(basket_revenue), 2) AS total_spend,
    ROUND(AVG(basket_revenue), 2) AS avg_basket_value,
    COUNT(DISTINCT day) AS shopping_days,
    MIN(day) AS first_purchase_day,
    MAX(day) AS last_purchase_day

FROM argus.v_basket_summary
GROUP BY household_key;

SELECT *
FROM argus.v_household_behavior
ORDER BY total_spend DESC
LIMIT 20;


/*
STEP 9.9 — CUSTOMER SPENDING DISTRIBUTION

Objective:
Examine how customer spending is distributed.

Calculate:
- Average household spending
- Median household spending
- Standard deviation
- 25th and 75th percentiles
- 90th and 95th percentiles

These statistics will help identify spending
inequality, unusually valuable customers,
and appropriate segmentation thresholds.

They also prepare the data for hypothesis testing.
*/

SELECT
    ROUND(AVG(total_spend), 2) AS mean_spend,

    ROUND(
        PERCENTILE_CONT(0.50) WITHIN GROUP (
            ORDER BY total_spend
        )::NUMERIC, 2
    ) AS median_spend,

    ROUND(STDDEV_SAMP(total_spend), 2)
        AS stddev_spend,

    ROUND(
        PERCENTILE_CONT(0.25) WITHIN GROUP (
            ORDER BY total_spend
        )::NUMERIC, 2
    ) AS p25_spend,

    ROUND(
        PERCENTILE_CONT(0.75) WITHIN GROUP (
            ORDER BY total_spend
        )::NUMERIC, 2
    ) AS p75_spend,

    ROUND(
        PERCENTILE_CONT(0.90) WITHIN GROUP (
            ORDER BY total_spend
        )::NUMERIC, 2
    ) AS p90_spend,

    ROUND(
        PERCENTILE_CONT(0.95) WITHIN GROUP (
            ORDER BY total_spend
        )::NUMERIC, 2
    ) AS p95_spend

FROM argus.v_household_behavior;


/*
STEP 9.10 — DISCOUNT AND COUPON ACTIVITY

Objective:
Determine how frequently coupon discounts occur
and compare basket values for baskets with and
without recorded coupon discounts.

This is descriptive analysis, not evidence that
coupons caused changes in spending.

The coupon indicator is based on transaction
discount fields rather than campaign assignments.
*/

 


/*
STEP 9.11 — CUMULATIVE DEPARTMENT REVENUE

Objective:
Apply Pareto-style analysis to determine whether
a small number of departments account for most sales.

Calculate cumulative revenue and cumulative
revenue percentages using window functions.

This helps identify major revenue drivers.
*/

WITH department_revenue AS (
    SELECT
        p.department,
        SUM(t.sales_value) AS revenue

    FROM argus.fact_transactions t
    JOIN argus.dim_product p
        ON t.product_id = p.product_id

    GROUP BY p.department
)

SELECT
    department,
    ROUND(revenue, 2) AS revenue,

    ROUND(
        SUM(revenue) OVER (
            ORDER BY revenue DESC, department
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ), 2
    ) AS cumulative_revenue,

    ROUND(
        100.0 *
        SUM(revenue) OVER (
            ORDER BY revenue DESC, department
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        )
        / NULLIF(SUM(revenue) OVER (), 0),
        2
    ) AS cumulative_revenue_pct

FROM department_revenue
ORDER BY revenue DESC, department;


/*
STEP 9.12 — WEEKLY DATA QUALITY VALIDATION

Objective:
Confirm that the weekly dataset has the expected
number of observations and no missing week numbers.

This is essential before fitting time-series
forecasting models.

The original dataset contains approximately
102 weeks of transaction activity.
*/

SELECT
    MIN(week_no) AS first_week,
    MAX(week_no) AS last_week,
    COUNT(DISTINCT week_no) AS observed_weeks,

    MAX(week_no) - MIN(week_no) + 1
        AS expected_consecutive_weeks

FROM argus.v_weekly_performance;


/*
STEP 9.13 — FINAL REVENUE AND BASKET VALIDATION

Objective:
Verify that basket aggregation preserves the
original transaction revenue.

Expected source benchmarks:
- Transaction rows: 2,595,732
- Basket count: 276,484
- Total revenue: $8,057,463.08

The transaction and basket revenue totals
must match before proceeding to statistical
analysis and predictive modeling.
*/

SELECT
    (SELECT COUNT(*)
     FROM argus.fact_transactions)
        AS transaction_rows,

    (SELECT COUNT(*)
     FROM argus.v_basket_summary)
        AS basket_count,

    (SELECT ROUND(SUM(sales_value), 2)
     FROM argus.fact_transactions)
        AS transaction_revenue,

    (SELECT ROUND(SUM(basket_revenue), 2)
     FROM argus.v_basket_summary)
        AS basket_revenue;


/*
Verify grocery revenue directly from the
transaction and product dimension tables.
*/

