
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]

RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
REPORTS = BASE / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

# Load original and cleaned datasets
raw_transactions = pd.read_csv(RAW / "transaction_data.csv")
clean_transactions = pd.read_csv(
    PROCESSED / "transactions_clean.csv"
)

raw_products = pd.read_csv(RAW / "product.csv")
clean_products = pd.read_csv(
    PROCESSED / "product_clean.csv"
)

results = []

def check(name, condition, details):
    results.append({
        "check": name,
        "status": "PASS" if condition else "FAIL",
        "details": details
    })

# Validate transaction and product counts
check(
    "Transaction row count",
    len(raw_transactions) == len(clean_transactions),
    f"Raw: {len(raw_transactions):,}; Clean: {len(clean_transactions):,}"
)

check(
    "Product row count",
    len(raw_products) == len(clean_products),
    f"Raw: {len(raw_products):,}; Clean: {len(clean_products):,}"
)

# Validate revenue preservation
raw_sales = raw_transactions["SALES_VALUE"].sum()
clean_sales = clean_transactions["SALES_VALUE"].sum()

check(
    "Revenue preservation",
    abs(raw_sales - clean_sales) < 0.01,
    f"Raw: ${raw_sales:,.2f}; Clean: ${clean_sales:,.2f}"
)

# Validate product identifiers
check(
    "Unique product identifiers",
    clean_products["PRODUCT_ID"].is_unique,
    "PRODUCT_ID must be unique in the product catalog"
)

check(
    "Transaction product matching",
    clean_transactions["PRODUCT_ID"].isin(
        clean_products["PRODUCT_ID"]
    ).all(),
    "Every transaction must reference a known product"
)

# Validate gasoline classification
fuel_lookup = clean_products.set_index(
    "PRODUCT_ID"
)["is_gasoline"]

expected_fuel = (
    clean_transactions["PRODUCT_ID"]
    .map(fuel_lookup)
    .fillna(False)
    .astype(bool)
)

check(
    "Gasoline classification",
    clean_transactions["is_gasoline"].equals(expected_fuel),
    f"Gasoline transaction rows: {expected_fuel.sum():,}"
)

# Validate gasoline quantity adjustment
fuel_mask = expected_fuel

fuel_expected_quantity = (
    clean_transactions.loc[fuel_mask, "QUANTITY"] / 1000
)

fuel_actual_quantity = clean_transactions.loc[
    fuel_mask, "QUANTITY_ADJUSTED"
]

check(
    "Gasoline quantity adjustment",
    (
        (fuel_actual_quantity - fuel_expected_quantity)
        .abs() < 1e-9
    ).all(),
    "Gasoline quantities must equal original quantity / 1000"
)

# Validate non-gasoline quantities
non_fuel_mask = ~fuel_mask

check(
    "Non-gasoline quantities",
    (
        clean_transactions.loc[
            non_fuel_mask, "QUANTITY_ADJUSTED"
        ]
        ==
        clean_transactions.loc[
            non_fuel_mask, "QUANTITY"
        ]
    ).all(),
    "Non-gasoline quantities must remain unchanged"
)

# Validate zero-quantity flags
check(
    "Zero-quantity flags",
    clean_transactions["is_zero_quantity"].equals(
        clean_transactions["QUANTITY"] == 0
    ),
    "Every zero-quantity flag must match the quantity value"
)

# Validate zero-sales flags
check(
    "Zero-sales flags",
    clean_transactions["is_zero_sales"].equals(
        clean_transactions["SALES_VALUE"] == 0
    ),
    "Every zero-sales flag must match the sales value"
)

# Validate positive discount flags
check(
    "Positive discount flags",
    clean_transactions[
        "is_positive_retail_discount"
    ].equals(
        clean_transactions["RETAIL_DISC"] > 0
    ),
    "Positive discount flags must match retail discount values"
)

# Validate unknown departments
check(
    "Unknown department standardization",
    clean_products["DEPARTMENT"].notna().all()
    and clean_products["DEPARTMENT"].str.strip().ne("").all(),
    "Departments must not contain null or blank values"
)

# Validate absence of negative sales and quantities
check(
    "Nonnegative sales",
    (clean_transactions["SALES_VALUE"] >= 0).all(),
    "Sales values must not be negative"
)

check(
    "Nonnegative quantities",
    (clean_transactions["QUANTITY"] >= 0).all(),
    "Quantities must not be negative"
)

# Validate no missing values in essential fields
essential_columns = [
    "household_key",
    "BASKET_ID",
    "DAY",
    "PRODUCT_ID",
    "QUANTITY",
    "SALES_VALUE"
]

check(
    "Essential field completeness",
    clean_transactions[essential_columns].notna().all().all(),
    "Essential transaction fields must not contain missing values"
)

# Export validation results
validation_df = pd.DataFrame(results)

validation_df.to_csv(
    REPORTS / "post_cleaning_validation.csv",
    index=False
)

print("\nARGUS | POST-CLEANING VALIDATION")
print(validation_df.to_string(index=False))

passed = (validation_df["status"] == "PASS").sum()
failed = (validation_df["status"] == "FAIL").sum()

print(f"\nChecks passed: {passed}")
print(f"Checks failed: {failed}")

if failed:
    raise SystemExit(
        "Validation failed. Review the report before proceeding."
    )

print("\nAll post-cleaning validation checks passed.")
