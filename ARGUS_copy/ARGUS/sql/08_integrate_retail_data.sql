ALTER TABLE argus.dim_household
ADD COLUMN age_desc TEXT,
ADD COLUMN marital_status_code TEXT,
ADD COLUMN income_desc TEXT,
ADD COLUMN homeowner_desc TEXT,
ADD COLUMN hh_comp_desc TEXT,
ADD COLUMN household_size_desc TEXT,
ADD COLUMN kid_category_desc TEXT;

CREATE TABLE argus.stg_household_demographics (
    age_desc TEXT,
    marital_status_code TEXT,
    income_desc TEXT,
    homeowner_desc TEXT,
    hh_comp_desc TEXT,
    household_size_desc TEXT,
    kid_category_desc TEXT,
    household_key INTEGER
);

---------

UPDATE argus.dim_household h
SET
    age_desc = d.age_desc,
    marital_status_code = d.marital_status_code,
    income_desc = d.income_desc,
    homeowner_desc = d.homeowner_desc,
    hh_comp_desc = d.hh_comp_desc,
    household_size_desc = d.household_size_desc,
    kid_category_desc = d.kid_category_desc
FROM argus.stg_household_demographics d
WHERE h.household_key = d.household_key;

-------------

SELECT
    COUNT(*) AS total_households,
    COUNT(age_desc) AS households_with_demographics,
    COUNT(*) - COUNT(age_desc) AS households_without_demographics
FROM argus.dim_household;

----------------

CREATE TABLE argus.dim_campaign (
    campaign INTEGER PRIMARY KEY,
    description TEXT,
    start_day INTEGER,
    end_day INTEGER
);

CREATE TABLE argus.bridge_household_campaign (
    household_key INTEGER NOT NULL,
    campaign INTEGER NOT NULL,
    description TEXT,
    FOREIGN KEY (household_key)
        REFERENCES argus.dim_household(household_key),
    FOREIGN KEY (campaign)
        REFERENCES argus.dim_campaign(campaign)
);

-----------------------------

CREATE TABLE argus.bridge_coupon_product (
    coupon_upc BIGINT,
    product_id BIGINT,
    campaign INTEGER,
    FOREIGN KEY (product_id)
        REFERENCES argus.dim_product(product_id),
    FOREIGN KEY (campaign)
        REFERENCES argus.dim_campaign(campaign)
);

CREATE TABLE argus.fact_coupon_redemption (
    household_key INTEGER,
    day INTEGER,
    coupon_upc BIGINT,
    campaign INTEGER,
    FOREIGN KEY (household_key)
        REFERENCES argus.dim_household(household_key),
    FOREIGN KEY (campaign)
        REFERENCES argus.dim_campaign(campaign)
);
-------------------------------

SELECT 'dim_household' AS table_name, COUNT(*) AS row_count
FROM argus.dim_household

UNION ALL

SELECT 'dim_campaign', COUNT(*)
FROM argus.dim_campaign

UNION ALL

SELECT 'bridge_household_campaign', COUNT(*)
FROM argus.bridge_household_campaign

UNION ALL

SELECT 'bridge_coupon_product', COUNT(*)
FROM argus.bridge_coupon_product

UNION ALL

SELECT 'fact_coupon_redemption', COUNT(*)
FROM argus.fact_coupon_redemption;

----------------------------------
SELECT *
FROM argus.dim_campaign
WHERE start_day > end_day;

-------------------------------

SELECT
    household_key,
    campaign,
    COUNT(*) AS duplicate_count
FROM argus.bridge_household_campaign
GROUP BY household_key, campaign
HAVING COUNT(*) > 1;


---------------------

SELECT
    coupon_upc,
    product_id,
    campaign,
    COUNT(*) AS duplicate_count
FROM argus.bridge_coupon_product
GROUP BY coupon_upc, product_id, campaign
HAVING COUNT(*) > 1;


------------------------


/*

Protect transaction revenue from duplicate joins
This is especially important for ARGUS.

A household can have multiple campaign assignments, and a coupon can apply to multiple products. Joining these tables directly to transactions can multiply rows and inflate revenue.

For example, this query is potentially dangerous:
SELECT SUM(t.sales_value)
FROM argus.fact_transactions t
JOIN argus.bridge_household_campaign c
    ON t.household_key = c.household_key;

Instead, when checking whether a household was targeted by any campaign, use EXISTS:
*/

SELECT
    SUM(t.sales_value) AS revenue_from_targeted_households
FROM argus.fact_transactions t
WHERE EXISTS (
    SELECT 1
    FROM argus.bridge_household_campaign c
    WHERE c.household_key = t.household_key
);

--------------------

-- to confirm that numbers rmeain unchaged

SELECT
    COUNT(*) AS transaction_rows,
    ROUND(SUM(sales_value), 2) AS total_revenue
FROM argus.fact_transactions;