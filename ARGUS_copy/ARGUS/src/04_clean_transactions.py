
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]

RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
REPORTS = BASE / "reports"

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# Load raw datasets
transactions = pd.read_csv(RAW / "transaction_data.csv")
products = pd.read_csv(RAW / "product.csv")

original_transaction_count = len(transactions)
original_product_count = len(products)
original_total_sales = transactions["SALES_VALUE"].sum()

print("\nARGUS | DATA CLEANING")
print(f"Original transactions: {original_transaction_count:,}")
print(f"Original products: {original_product_count:,}")

# Standardize product descriptions
category_columns = [
    "DEPARTMENT",
    "COMMODITY_DESC",
    "SUB_COMMODITY_DESC"
]

for col in category_columns:
    products[col] = (
        products[col]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("UNKNOWN")
    )

# Validate product identifiers
if products["PRODUCT_ID"].isna().any():
    raise ValueError("Missing PRODUCT_ID values in product catalog.")

if products["PRODUCT_ID"].duplicated().any():
    raise ValueError("Duplicate PRODUCT_ID values in product catalog.")

# Identify gasoline products
products["is_gasoline"] = (
    products["SUB_COMMODITY_DESC"]
    .str.contains("GASOLINE", case=False, na=False)
)

# Identify unknown product categories
products["is_unknown_department"] = (
    products["DEPARTMENT"] == "UNKNOWN"
)

# Save cleaned product catalog
products.to_csv(
    PROCESSED / "product_clean.csv",
    index=False
)

# Normalize negligible floating-point values
financial_columns = [
    "SALES_VALUE",
    "RETAIL_DISC",
    "COUPON_DISC",
    "COUPON_MATCH_DISC"
]

near_zero_counts = {}

for col in financial_columns:
    near_zero_mask = (
        transactions[col].notna()
        & (transactions[col] != 0)
        & (transactions[col].abs() < 1e-6)
    )

    near_zero_counts[col] = int(near_zero_mask.sum())

    transactions.loc[near_zero_mask, col] = 0.0

# Match product classifications to transactions
fuel_lookup = products.set_index("PRODUCT_ID")["is_gasoline"]

transactions["is_unknown_product"] = (
    ~transactions["PRODUCT_ID"].isin(products["PRODUCT_ID"])
)

transactions["is_gasoline"] = (
    transactions["PRODUCT_ID"]
    .map(fuel_lookup)
    .fillna(False)
    .astype(bool)
)

# Preserve original quantities and adjust gasoline quantities
transactions["QUANTITY_ADJUSTED"] = (
    transactions["QUANTITY"].astype(float)
)

fuel_mask = transactions["is_gasoline"]

transactions.loc[fuel_mask, "QUANTITY_ADJUSTED"] = (
    transactions.loc[fuel_mask, "QUANTITY"] / 1000
)

# Create transaction quality flags
transactions["is_zero_quantity"] = (
    transactions["QUANTITY"] == 0
)

transactions["is_zero_sales"] = (
    transactions["SALES_VALUE"] == 0
)

transactions["is_positive_retail_discount"] = (
    transactions["RETAIL_DISC"] > 0
)

transactions["is_negative_sales"] = (
    transactions["SALES_VALUE"] < 0
)

transactions["is_negative_quantity"] = (
    transactions["QUANTITY"] < 0
)

# Validate cleaning results
if len(transactions) != original_transaction_count:
    raise ValueError("Transaction row count changed during cleaning.")

if len(products) != original_product_count:
    raise ValueError("Product row count changed during cleaning.")

cleaned_total_sales = transactions["SALES_VALUE"].sum()

if abs(cleaned_total_sales - original_total_sales) > 0.01:
    raise ValueError("Total sales changed unexpectedly.")

if transactions["is_unknown_product"].any():
    raise ValueError("Transactions reference unknown PRODUCT_ID values.")

non_fuel_mask = ~fuel_mask

if not transactions.loc[
    non_fuel_mask, "QUANTITY_ADJUSTED"
].equals(
    transactions.loc[non_fuel_mask, "QUANTITY"].astype(float)
):
    raise ValueError("Non-gasoline quantities changed unexpectedly.")

# Save cleaned transactions
transactions.to_csv(
    PROCESSED / "transactions_clean.csv",
    index=False
)

# Generate cleaning summary
summary = {
    "original_transaction_rows": original_transaction_count,
    "cleaned_transaction_rows": len(transactions),
    "original_product_rows": original_product_count,
    "cleaned_product_rows": len(products),
    "gasoline_product_rows": int(
        products["is_gasoline"].sum()
    ),
    "gasoline_transaction_rows": int(fuel_mask.sum()),
    "zero_quantity_rows": int(
        transactions["is_zero_quantity"].sum()
    ),
    "zero_sales_rows": int(
        transactions["is_zero_sales"].sum()
    ),
    "positive_retail_discount_rows": int(
        transactions["is_positive_retail_discount"].sum()
    ),
    "negative_sales_rows": int(
        transactions["is_negative_sales"].sum()
    ),
    "negative_quantity_rows": int(
        transactions["is_negative_quantity"].sum()
    ),
    "unknown_product_rows": int(
        transactions["is_unknown_product"].sum()
    ),
    "unknown_department_products": int(
        products["is_unknown_department"].sum()
    ),
    "near_zero_sales_values_normalized": near_zero_counts[
        "SALES_VALUE"
    ],
    "near_zero_retail_discounts_normalized": near_zero_counts[
        "RETAIL_DISC"
    ],
    "near_zero_coupon_discounts_normalized": near_zero_counts[
        "COUPON_DISC"
    ],
    "near_zero_coupon_match_discounts_normalized": near_zero_counts[
        "COUPON_MATCH_DISC"
    ],
    "original_total_sales": round(original_total_sales, 2),
    "cleaned_total_sales": round(cleaned_total_sales, 2)
}

summary_df = pd.DataFrame(
    summary.items(),
    columns=["metric", "value"]
)

summary_df.to_csv(
    REPORTS / "cleaning_summary.csv",
    index=False
)

# Display cleaning results
print("\nCLEANING SUMMARY")
print(summary_df.to_string(index=False))

print("\nGASOLINE QUANTITY ADJUSTMENT")

gasoline_sample = (
    transactions.loc[
        fuel_mask,
        [
            "PRODUCT_ID",
            "QUANTITY",
            "QUANTITY_ADJUSTED",
            "SALES_VALUE"
        ]
    ]
    .nlargest(10, "QUANTITY")
)

print(gasoline_sample.to_string(index=False))

print("\nOUTPUT FILES")
print(PROCESSED / "product_clean.csv")
print(PROCESSED / "transactions_clean.csv")
print(REPORTS / "cleaning_summary.csv")

print("\nARGUS data cleaning completed successfully.")
