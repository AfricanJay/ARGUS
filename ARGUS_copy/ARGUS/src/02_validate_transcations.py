
from pathlib import Path
import pandas as pd

# ==========================================
# ARGUS - TRANSACTION DATA VALIDATION
# ==========================================

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
REPORTS = BASE / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

# Load transaction data
df = pd.read_csv(
    RAW / "transaction_data.csv"
)

print("\n" + "=" * 55)
print("ARGUS | TRANSACTION DATA VALIDATION")
print("=" * 55)

# ==========================================
# 1. NUMERIC DISTRIBUTIONS
# ==========================================

numeric_cols = [
    "QUANTITY",
    "SALES_VALUE",
    "RETAIL_DISC",
    "COUPON_DISC",
    "COUPON_MATCH_DISC",
    "DAY",
    "WEEK_NO",
    "TRANS_TIME"
]

print("\n1. NUMERIC DISTRIBUTIONS")

print(
    df[numeric_cols]
    .describe(
        percentiles=[0.01, 0.05, 0.50, 0.95, 0.99]
    )
    .to_string()
)

# ==========================================
# 2. FINANCIAL VALUE VALIDATION
# ==========================================

print("\n2. FINANCIAL VALUE VALIDATION")

financial_cols = [
    "QUANTITY",
    "SALES_VALUE",
    "RETAIL_DISC",
    "COUPON_DISC",
    "COUPON_MATCH_DISC"
]

financial_results = []

for col in financial_cols:

    negative = int((df[col] < 0).sum())
    zero = int((df[col] == 0).sum())
    positive = int((df[col] > 0).sum())

    print(f"\n{col}")
    print(f"Negative values: {negative:,}")
    print(f"Zero values:     {zero:,}")
    print(f"Positive values: {positive:,}")

    financial_results.append({
        "column": col,
        "negative_count": negative,
        "zero_count": zero,
        "positive_count": positive,
        "minimum": df[col].min(),
        "maximum": df[col].max()
    })

# ==========================================
# 3. BASKET CONSISTENCY
# ==========================================

print("\n3. BASKET CONSISTENCY")

basket_check = df.groupby("BASKET_ID").agg(
    households=("household_key", "nunique"),
    days=("DAY", "nunique"),
    stores=("STORE_ID", "nunique")
)

multi_household = int(
    (basket_check["households"] > 1).sum()
)

multi_day = int(
    (basket_check["days"] > 1).sum()
)

multi_store = int(
    (basket_check["stores"] > 1).sum()
)

print(
    f"Baskets with multiple households: {multi_household:,}"
)

print(
    f"Baskets spanning multiple days:   {multi_day:,}"
)

print(
    f"Baskets spanning multiple stores: {multi_store:,}"
)

# ==========================================
# 4. PRODUCT FOREIGN-KEY VALIDATION
# ==========================================

print("\n4. PRODUCT RELATIONSHIP VALIDATION")

products = pd.read_csv(
    RAW / "product.csv",
    usecols=["PRODUCT_ID"]
)

missing_products = ~df["PRODUCT_ID"].isin(
    products["PRODUCT_ID"]
)

unmatched_count = int(missing_products.sum())

print(
    f"Transaction rows with unmatched products: "
    f"{unmatched_count:,}"
)

# ==========================================
# 5. TIME COVERAGE
# ==========================================

print("\n5. TIME COVERAGE")

print(f"Minimum DAY: {df['DAY'].min()}")
print(f"Maximum DAY: {df['DAY'].max()}")

print(f"Minimum WEEK_NO: {df['WEEK_NO'].min()}")
print(f"Maximum WEEK_NO: {df['WEEK_NO'].max()}")

print(
    f"Distinct days: {df['DAY'].nunique():,}"
)

print(
    f"Distinct weeks: {df['WEEK_NO'].nunique():,}"
)

# ==========================================
# 6. SAVE VALIDATION REPORTS
# ==========================================

print("\n6. SAVING REPORTS")

summary = {
    "total_transaction_rows": len(df),
    "unique_households": df["household_key"].nunique(),
    "unique_baskets": df["BASKET_ID"].nunique(),
    "unique_products": df["PRODUCT_ID"].nunique(),
    "total_sales_value": df["SALES_VALUE"].sum(),
    "negative_sales_rows": int(
        (df["SALES_VALUE"] < 0).sum()
    ),
    "zero_sales_rows": int(
        (df["SALES_VALUE"] == 0).sum()
    ),
    "negative_quantity_rows": int(
        (df["QUANTITY"] < 0).sum()
    ),
    "unmatched_product_rows": unmatched_count,
    "multi_household_baskets": multi_household,
    "multi_day_baskets": multi_day,
    "multi_store_baskets": multi_store
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["metric", "value"]
)

summary_df.to_csv(
    REPORTS / "transaction_validation.csv",
    index=False
)

financial_df = pd.DataFrame(financial_results)

financial_df.to_csv(
    REPORTS / "financial_validation.csv",
    index=False
)

print("\nReports saved:")
print("reports/transaction_validation.csv")
print("reports/financial_validation.csv")

print("\n" + "=" * 55)
print("VALIDATION COMPLETE")
print("=" * 55)
