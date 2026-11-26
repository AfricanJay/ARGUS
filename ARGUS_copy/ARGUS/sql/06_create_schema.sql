
CREATE SCHEMA argus;

CREATE TABLE argus.dim_product (
    product_id BIGINT PRIMARY KEY,
    manufacturer INTEGER,
    department TEXT,
    brand TEXT,
    commodity_desc TEXT,
    sub_commodity_desc TEXT,
    curr_size_of_product TEXT,
    is_gasoline BOOLEAN,
    is_unknown_department BOOLEAN
);

CREATE TABLE argus.dim_household (
    household_key INTEGER PRIMARY KEY
);

CREATE TABLE argus.fact_transactions (
    transaction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    household_key INTEGER NOT NULL,
    basket_id BIGINT NOT NULL,
    day INTEGER NOT NULL,
    product_id BIGINT NOT NULL,
    quantity NUMERIC(15,3) NOT NULL,
    sales_value NUMERIC(14,4) NOT NULL,
    store_id INTEGER NOT NULL,
    retail_disc NUMERIC(14,4),
    trans_time INTEGER,
    week_no INTEGER,
    coupon_disc NUMERIC(14,4),
    coupon_match_disc NUMERIC(14,4),
    quantity_adjusted NUMERIC(15,3),
    is_unknown_product BOOLEAN,
    is_gasoline BOOLEAN,
    is_zero_quantity BOOLEAN,
    is_zero_sales BOOLEAN,
    is_positive_retail_discount BOOLEAN,
    is_negative_sales BOOLEAN,
    is_negative_quantity BOOLEAN,

    CONSTRAINT fk_transaction_product
        FOREIGN KEY (product_id)
        REFERENCES argus.dim_product(product_id),

    CONSTRAINT fk_transaction_household
        FOREIGN KEY (household_key)
        REFERENCES argus.dim_household(household_key)
);

SELECT
    table_schema,
    table_name
FROM information_schema.tables
WHERE table_schema = 'argus'
ORDER BY table_name;