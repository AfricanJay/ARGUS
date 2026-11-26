
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
REPORTS = BASE / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW / "transaction_data.csv")
products = pd.read_csv(RAW / "product.csv")

# Add product descriptions for investigation
df = df.merge(
    products[
        [
            "PRODUCT_ID",
            "DEPARTMENT",
            "COMMODITY_DESC",
            "SUB_COMMODITY_DESC"
        ]
    ],
    on="PRODUCT_ID",
    how="left",
    validate="many_to_one"
)

# Investigate zero quantities and zero sales
zero_cases = df[
    (df["QUANTITY"] == 0) |
    (df["SALES_VALUE"] == 0)
]

print("\nZero quantity and sales analysis")
print("Zero quantity:", (df["QUANTITY"] == 0).sum())
print("Zero sales:", (df["SALES_VALUE"] == 0).sum())

print(
    "Both zero:",
    (
        (df["QUANTITY"] == 0) &
        (df["SALES_VALUE"] == 0)
    ).sum()
)

print("\nDepartments with most zero cases:")
print(
    zero_cases["DEPARTMENT"]
    .value_counts()
    .head(15)
    .to_string()
)

# Investigate extreme quantities
print("\nTop 20 highest quantities:")

extreme_quantities = df.nlargest(
    20, "QUANTITY"
)

print(
    extreme_quantities[
        [
            "PRODUCT_ID",
            "DEPARTMENT",
            "COMMODITY_DESC",
            "QUANTITY",
            "SALES_VALUE"
        ]
    ].to_string(index=False)
)

# Investigate positive retail discounts
positive_discounts = df[
    df["RETAIL_DISC"] > 0
]

print("\nPositive retail discounts:")
print(
    positive_discounts[
        [
            "PRODUCT_ID",
            "DEPARTMENT",
            "QUANTITY",
            "SALES_VALUE",
            "RETAIL_DISC"
        ]
    ].to_string(index=False)
)

# Investigate highest sales values
print("\nTop 20 highest sales values:")

high_sales = df.nlargest(
    20, "SALES_VALUE"
)

print(
    high_sales[
        [
            "PRODUCT_ID",
            "DEPARTMENT",
            "COMMODITY_DESC",
            "QUANTITY",
            "SALES_VALUE"
        ]
    ].to_string(index=False)
)

# Save compact investigation files
extreme_quantities.to_csv(
    REPORTS / "extreme_quantities.csv",
    index=False
)

positive_discounts.to_csv(
    REPORTS / "positive_discounts.csv",
    index=False
)

zero_cases[
    [
        "PRODUCT_ID",
        "DEPARTMENT",
        "QUANTITY",
        "SALES_VALUE",
        "RETAIL_DISC"
    ]
].head(1000).to_csv(
    REPORTS / "zero_value_samples.csv",
    index=False
)

print("\nInvestigation complete.")
