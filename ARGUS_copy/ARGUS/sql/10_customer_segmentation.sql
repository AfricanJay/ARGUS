
/*
STEP 10.1 — CUSTOMER RFM METRICS

Objective:
Calculate recency, frequency, and monetary value
for every household.

Recency = final dataset day - last purchase day.
Frequency = number of baskets.
Monetary = total spending.

We use the dataset's final transaction day
instead of the current calendar date.
*/

CREATE OR REPLACE VIEW argus.v_customer_rfm AS
WITH observation_period AS (
    SELECT MAX(day) AS final_day
    FROM argus.fact_transactions
)

SELECT
    h.household_key,

    o.final_day - h.last_purchase_day
        AS recency_days,

    h.total_baskets AS frequency,
    h.total_spend AS monetary_value,

    h.first_purchase_day,
    h.last_purchase_day,
    h.shopping_days,
    h.avg_basket_value

FROM argus.v_household_behavior h
CROSS JOIN observation_period o;


/*
STEP 10.2 — ASSIGN RFM SCORES

Objective:
Score customers from 1 to 5 for each RFM metric.

Higher scores indicate:
- More recent purchasing
- More frequent purchasing
- Higher total spending

NTILE(5) divides customers into five
approximately equal-sized ranking groups.

Household_key provides deterministic ordering
when customers have identical metric values.
*/

CREATE OR REPLACE VIEW argus.v_customer_rfm_scores AS
WITH scores AS (
    SELECT
        *,

        NTILE(5) OVER (
            ORDER BY recency_days DESC, household_key
        ) AS r_score,

        NTILE(5) OVER (
            ORDER BY frequency ASC, household_key
        ) AS f_score,

        NTILE(5) OVER (
            ORDER BY monetary_value ASC, household_key
        ) AS m_score

    FROM argus.v_customer_rfm
)

SELECT
    *,
    r_score + f_score + m_score AS rfm_total_score,

    CONCAT(r_score, f_score, m_score)
        AS rfm_code

FROM scores;


/*
STEP 10.3 — CUSTOMER SEGMENTATION

Objective:
Convert numerical RFM scores into meaningful
customer segments.

Segments:
- Champions
- Loyal Customers
- Big Spenders
- At Risk
- New or Occasional
- Regular Customers

These are descriptive segments based on
observed purchasing behavior.

They do not establish future churn or
customer lifetime value.
*/

CREATE OR REPLACE VIEW argus.v_customer_segments AS
SELECT
    *,

    CASE
        WHEN r_score >= 4
             AND f_score >= 4
             AND m_score >= 4
            THEN 'Champions'

        WHEN r_score <= 2
             AND f_score >= 4
            THEN 'At Risk'

        WHEN r_score >= 3
             AND f_score >= 4
            THEN 'Loyal Customers'

        WHEN m_score >= 4
            THEN 'Big Spenders'

        WHEN r_score >= 4
             AND f_score <= 2
            THEN 'New or Occasional'

        ELSE 'Regular Customers'
    END AS customer_segment

FROM argus.v_customer_rfm_scores;


/*
STEP 10.4 — CUSTOMER SEGMENT PERFORMANCE

Objective:
Calculate the number of customers, total revenue,
average spending, and revenue contribution
for each customer segment.

This identifies which customer groups contribute
the greatest share of retail revenue.
*/

WITH segment_summary AS (
    SELECT
        customer_segment,
        COUNT(*) AS households,
        SUM(monetary_value) AS revenue,
        AVG(monetary_value) AS avg_customer_spend,
        AVG(frequency) AS avg_baskets,
        AVG(recency_days) AS avg_recency

    FROM argus.v_customer_segments
    GROUP BY customer_segment
)

SELECT
    customer_segment,
    households,
    ROUND(revenue, 2) AS revenue,

    ROUND(avg_customer_spend, 2)
        AS avg_customer_spend,

    ROUND(avg_baskets, 2) AS avg_baskets,
    ROUND(avg_recency, 2) AS avg_recency,

    ROUND(
        100.0 * revenue
        / NULLIF(SUM(revenue) OVER (), 0),
        2
    ) AS revenue_share_pct,

    ROUND(
        100.0 * households
        / NULLIF(SUM(households) OVER (), 0),
        2
    ) AS household_share_pct

FROM segment_summary
ORDER BY revenue DESC;


/*
STEP 10.5 — CUSTOMER PURCHASE INTERVALS

Objective:
Calculate the number of days between
consecutive shopping days for each household.

LAG() retrieves the previous shopping day.

DISTINCT prevents multiple baskets purchased
on the same day from being treated as
separate days in the interval calculation.

The results reveal customer shopping cadence
and can support future inactivity modeling.
*/

WITH shopping_days AS (
    SELECT DISTINCT
        household_key,
        day
    FROM argus.v_basket_summary
),

purchase_history AS (
    SELECT
        household_key,
        day,

        LAG(day) OVER (
            PARTITION BY household_key
            ORDER BY day
        ) AS previous_purchase_day

    FROM shopping_days
),

purchase_intervals AS (
    SELECT
        household_key,
        day - previous_purchase_day
            AS days_between_purchases

    FROM purchase_history
    WHERE previous_purchase_day IS NOT NULL
)

SELECT
    household_key,
    COUNT(*) AS observed_intervals,

    ROUND(AVG(days_between_purchases), 2)
        AS avg_days_between_purchases,

    MIN(days_between_purchases)
        AS shortest_interval,

    MAX(days_between_purchases)
        AS longest_interval,

    ROUND(
        STDDEV_SAMP(days_between_purchases),
        2
    ) AS interval_stddev

FROM purchase_intervals
GROUP BY household_key
ORDER BY avg_days_between_purchases;


/*
STEP 10.6 — POTENTIALLY INACTIVE CUSTOMERS

Objective:
Identify households that have not purchased
within the last 30, 60, or 90 observed days.

These thresholds are exploratory business rules,
not statistically validated churn definitions.

A household with high recency may have stopped
shopping, but actual churn cannot be confirmed
from this dataset alone.
*/

SELECT
    household_key,
    recency_days,
    frequency,
    monetary_value,

    CASE
        WHEN recency_days >= 90
            THEN '90+ Days Inactive'

        WHEN recency_days >= 60
            THEN '60-89 Days Inactive'

        WHEN recency_days >= 30
            THEN '30-59 Days Inactive'

        ELSE 'Recently Active'
    END AS inactivity_status

FROM argus.v_customer_rfm
ORDER BY recency_days DESC;


/*
STEP 10.7 — CUSTOMER REVENUE CONCENTRATION

Objective:
Determine how much revenue is generated
by the highest-spending households.

Rank households by total spending and
calculate cumulative revenue contributions.

This supports Pareto analysis and helps
quantify revenue concentration.
*/

WITH ranked_customers AS (
    SELECT
        household_key,
        monetary_value,

        ROW_NUMBER() OVER (
            ORDER BY monetary_value DESC, household_key
        ) AS spending_rank,

        SUM(monetary_value) OVER (
            ORDER BY monetary_value DESC, household_key
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) AS cumulative_revenue,

        SUM(monetary_value) OVER ()
            AS total_revenue,

        COUNT(*) OVER () AS total_households

    FROM argus.v_customer_rfm
)

SELECT
    household_key,
    spending_rank,
    monetary_value,

    ROUND(
        100.0 * spending_rank
        / NULLIF(total_households, 0),
        2
    ) AS cumulative_household_pct,

    ROUND(
        100.0 * cumulative_revenue
        / NULLIF(total_revenue, 0),
        2
    ) AS cumulative_revenue_pct

FROM ranked_customers
ORDER BY spending_rank;


/*
STEP 10.8 — SEGMENTATION VALIDATION

Objective:
Confirm that:
1. Every household receives one RFM record.
2. Every household receives one segment.
3. Segment revenue matches transaction revenue.
4. RFM scores remain between 1 and 5.

Expected:
- 2,500 households
- $8,057,463.08 total revenue
- Zero invalid RFM scores

These checks help ensure that segmentation
has not duplicated or excluded customers.
*/

SELECT
    COUNT(*) AS segmented_households,

    COUNT(DISTINCT household_key)
        AS unique_households,

    ROUND(SUM(monetary_value), 2)
        AS segmented_revenue,

    (SELECT ROUND(SUM(sales_value), 2)
     FROM argus.fact_transactions)
        AS transaction_revenue,

    COUNT(*) FILTER (
        WHERE r_score NOT BETWEEN 1 AND 5
           OR f_score NOT BETWEEN 1 AND 5
           OR m_score NOT BETWEEN 1 AND 5
    ) AS invalid_rfm_scores

FROM argus.v_customer_segments;
