
/*
11.0 — VERIFY DATABASE DEPENDENCIES

Check that all required tables exist.
Do not proceed with campaign analysis if any
campaign or coupon table is missing.
*/

SELECT
    to_regclass('argus.fact_transactions')
        AS transactions,
    to_regclass('argus.dim_product')
        AS products,
    to_regclass('argus.dim_campaign')
        AS campaigns,
    to_regclass('argus.bridge_household_campaign')
        AS household_campaigns,
    to_regclass('argus.bridge_coupon_product')
        AS coupon_products,
    to_regclass('argus.fact_coupon_redemption')
        AS coupon_redemptions;


/*
11.1 — BASKET COMPOSITION

Calculate the number of distinct non-gasoline
products in each basket.

Analyze average, median, and maximum basket size.

The view is deliberately constructed directly
from the transaction fact table.
*/

CREATE OR REPLACE VIEW argus.v_market_baskets AS
SELECT
    basket_id,
    household_key,
    day,
    COUNT(DISTINCT product_id) AS product_count
FROM argus.fact_transactions
WHERE is_gasoline IS FALSE
GROUP BY basket_id, household_key, day;

SELECT
    COUNT(*) AS eligible_baskets,
    ROUND(AVG(product_count), 2)
        AS avg_products_per_basket,
    PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY product_count
    ) AS median_products,
    MAX(product_count) AS max_products
FROM argus.v_market_baskets;


/*
11.2 — PRODUCT CO-PURCHASES

Identify products frequently bought together.

First remove duplicate product occurrences
within the same basket.

Then join basket products to themselves.

a.product_id < b.product_id prevents:
- Pairing a product with itself
- Counting both A-B and B-A separately

Only pairs appearing in at least 20 baskets
are returned. This is an exploratory threshold.
*/

CREATE OR REPLACE VIEW argus.v_product_pairs AS
WITH basket_products AS (
    SELECT DISTINCT
        basket_id,
        product_id
    FROM argus.fact_transactions
    WHERE is_gasoline IS FALSE
)

SELECT
    a.product_id AS product_a,
    b.product_id AS product_b,
    COUNT(*) AS baskets_together

FROM basket_products a
JOIN basket_products b
    ON a.basket_id = b.basket_id
   AND a.product_id < b.product_id

GROUP BY
    a.product_id,
    b.product_id

HAVING COUNT(*) >= 20;

SELECT
    pp.product_a,
    pa.commodity_desc AS product_a_commodity,
    pp.product_b,
    pb.commodity_desc AS product_b_commodity,
    pp.baskets_together

FROM argus.v_product_pairs pp
JOIN argus.dim_product pa
    ON pp.product_a = pa.product_id
JOIN argus.dim_product pb
    ON pp.product_b = pb.product_id

ORDER BY pp.baskets_together DESC
LIMIT 30;


/*
11.3 — ASSOCIATION RULE METRICS

Calculate:
- Support
- Confidence A -> B
- Confidence B -> A
- Lift

Product frequency is counted by distinct
basket presence, not transaction line count.

The denominator includes all baskets with
at least one non-gasoline product.

The 20-basket threshold from 11.2 applies.
*/

CREATE OR REPLACE VIEW argus.v_product_affinity AS
WITH basket_products AS (
    SELECT DISTINCT
        basket_id,
        product_id
    FROM argus.fact_transactions
    WHERE is_gasoline IS FALSE
),

product_frequency AS (
    SELECT
        product_id,
        COUNT(*) AS product_baskets
    FROM basket_products
    GROUP BY product_id
),

total_baskets AS (
    SELECT COUNT(*) AS n
    FROM argus.v_market_baskets
)

SELECT
    pp.product_a,
    pp.product_b,
    pp.baskets_together,

    ROUND(
        pp.baskets_together::numeric
        / NULLIF(tb.n, 0),
        6
    ) AS support,

    ROUND(
        pp.baskets_together::numeric
        / NULLIF(fa.product_baskets, 0),
        4
    ) AS confidence_a_to_b,

    ROUND(
        pp.baskets_together::numeric
        / NULLIF(fb.product_baskets, 0),
        4
    ) AS confidence_b_to_a,

    ROUND(
        pp.baskets_together::numeric * tb.n
        / NULLIF(
            fa.product_baskets::numeric
            * fb.product_baskets,
            0
        ),
        4
    ) AS lift

FROM argus.v_product_pairs pp
JOIN product_frequency fa
    ON pp.product_a = fa.product_id
JOIN product_frequency fb
    ON pp.product_b = fb.product_id
CROSS JOIN total_baskets tb;

SELECT *
FROM argus.v_product_affinity
ORDER BY lift DESC, baskets_together DESC
LIMIT 30;


/*
11.4 — DEPARTMENT AFFINITY

Identify department pairs that occur
in the same shopping basket.

DISTINCT prevents repeated products within
a department from inflating pair counts.

The department-pair count represents
co-occurring baskets, not revenue.
*/

WITH basket_departments AS (
    SELECT DISTINCT
        t.basket_id,
        p.department
    FROM argus.fact_transactions t
    JOIN argus.dim_product p
        ON t.product_id = p.product_id
    WHERE t.is_gasoline IS FALSE
),

department_pairs AS (
    SELECT
        a.department AS department_a,
        b.department AS department_b,
        COUNT(*) AS baskets_together
    FROM basket_departments a
    JOIN basket_departments b
        ON a.basket_id = b.basket_id
       AND a.department < b.department
    GROUP BY a.department, b.department
)

SELECT *
FROM department_pairs
ORDER BY baskets_together DESC
LIMIT 30;


/*
11.5 — CAMPAIGN PARTICIPATION

Measure how many distinct households
were assigned to each campaign.

Use the household-campaign bridge rather
than joining campaign rows to transactions.

This prevents transaction multiplication.
*/

CREATE OR REPLACE VIEW argus.v_campaign_participation AS
SELECT
    c.campaign,
    c.description,
    c.start_day,
    c.end_day,
    COUNT(DISTINCT hc.household_key)
        AS targeted_households

FROM argus.dim_campaign c
LEFT JOIN argus.bridge_household_campaign hc
    ON c.campaign = hc.campaign

GROUP BY
    c.campaign,
    c.description,
    c.start_day,
    c.end_day;

SELECT *
FROM argus.v_campaign_participation
ORDER BY targeted_households DESC;


/*
11.6 — CAMPAIGN-PERIOD PURCHASE BEHAVIOR

Measure purchases made by targeted households
during each campaign's active day range.

Deduplicate household-campaign assignments
before joining.

A household can belong to several campaigns.
Therefore, the same purchase may be associated
with multiple campaigns when periods overlap.

Campaign revenue is descriptive and must not
be summed across campaigns as unique revenue.

This is not a causal estimate of campaign lift.
*/

CREATE OR REPLACE VIEW argus.v_campaign_period_sales AS
WITH assignments AS (
    SELECT DISTINCT
        household_key,
        campaign
    FROM argus.bridge_household_campaign
),

household_campaign_sales AS (
    SELECT
        a.campaign,
        a.household_key,
        COUNT(DISTINCT t.basket_id) AS baskets,
        COALESCE(SUM(t.sales_value), 0)
            AS revenue

    FROM assignments a
    JOIN argus.dim_campaign c
        ON a.campaign = c.campaign

    LEFT JOIN argus.fact_transactions t
        ON a.household_key = t.household_key
       AND t.day BETWEEN c.start_day AND c.end_day

    GROUP BY
        a.campaign,
        a.household_key
)

SELECT
    campaign,
    COUNT(*) AS targeted_households,
    COUNT(*) FILTER (
        WHERE baskets > 0
    ) AS purchasing_households,
    SUM(baskets) AS total_baskets,
    ROUND(SUM(revenue), 2) AS campaign_period_revenue,
    ROUND(AVG(revenue), 2)
        AS revenue_per_targeted_household

FROM household_campaign_sales
GROUP BY campaign;

SELECT
    c.campaign,
    c.description,
    s.targeted_households,
    s.purchasing_households,
    s.total_baskets,
    s.campaign_period_revenue,
    s.revenue_per_targeted_household

FROM argus.v_campaign_period_sales s
JOIN argus.dim_campaign c
    ON s.campaign = c.campaign
ORDER BY s.campaign_period_revenue DESC;


/*
11.7 — COUPON REDEMPTION ANALYSIS

Count redemption events and unique redeeming
households for each campaign.

Use the redemption fact directly.

Do not join the coupon-product bridge here:
a coupon may map to multiple products, and
raw coupon mappings contain duplicates.

A redemption event is not necessarily
a unique redeemed coupon or basket.
*/

CREATE OR REPLACE VIEW argus.v_campaign_redemptions AS
SELECT
    c.campaign,
    c.description,

    COUNT(r.coupon_upc)
        AS redemption_events,

    COUNT(DISTINCT r.household_key)
        AS redeeming_households,

    COUNT(DISTINCT r.coupon_upc)
        AS distinct_coupons_redeemed

FROM argus.dim_campaign c
LEFT JOIN argus.fact_coupon_redemption r
    ON c.campaign = r.campaign

GROUP BY
    c.campaign,
    c.description;

SELECT
    r.*,
    p.targeted_households,

    ROUND(
        100.0 * r.redeeming_households
        / NULLIF(p.targeted_households, 0),
        2
    ) AS redemption_household_pct

FROM argus.v_campaign_redemptions r
JOIN argus.v_campaign_participation p
    ON r.campaign = p.campaign

ORDER BY r.redemption_events DESC;


/*
11.8 — VALIDATION

Confirm that the new analytical views have
not changed the underlying transaction data.

Check:
- Original transaction count and revenue
- Original distinct basket count
- Total redemption events
- Number of campaigns

Expected original transactions: 2,595,732
Expected revenue: $8,057,463.08
Expected original baskets: 276,484

Campaign and redemption counts should match
the verified Phase 8 imports.
*/

SELECT
    COUNT(*) AS transaction_rows,
    COUNT(DISTINCT basket_id) AS baskets,
    ROUND(SUM(sales_value), 2) AS revenue
FROM argus.fact_transactions;

SELECT
    (SELECT COUNT(*)
     FROM argus.dim_campaign) AS campaigns,

    (SELECT COUNT(*)
     FROM argus.bridge_household_campaign)
        AS household_campaign_rows,

    (SELECT COUNT(*)
     FROM argus.fact_coupon_redemption)
        AS redemption_rows,

    (SELECT COALESCE(SUM(redemption_events), 0)
     FROM argus.v_campaign_redemptions)
        AS summarized_redemption_events;


/*
11.9 — VALIDATE PRODUCT PAIR COUNTS

Every product pair must appear together
in no more baskets than either individual
product appears in.

Return zero rows if the counts are valid.
*/

WITH product_frequency AS (
    SELECT
        product_id,
        COUNT(DISTINCT basket_id) AS basket_count
    FROM argus.fact_transactions
    WHERE is_gasoline IS FALSE
    GROUP BY product_id
)

SELECT
    p.product_a,
    p.product_b,
    p.baskets_together,
    a.basket_count AS a_baskets,
    b.basket_count AS b_baskets

FROM argus.v_product_pairs p
JOIN product_frequency a
    ON p.product_a = a.product_id
JOIN product_frequency b
    ON p.product_b = b.product_id

WHERE p.baskets_together > a.basket_count
   OR p.baskets_together > b.basket_count;
