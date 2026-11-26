
"""
PHASE 16 — ADVANCED CUSTOMER ANALYTICS

I developed a customer analytics framework using historical ARGUS
transactions to examine retention, purchasing frequency, repeat
shopping behavior, and customer value.

The analysis combines cohort-based retention measurement with
household-level purchasing metrics and revenue concentration.

Historical customer value is treated as an observed revenue measure,
not a prediction of future customer lifetime value.

Results are consolidated into one analytical report and workbook,
with selected charts prepared for the final ARGUS portfolio.
"""

from pathlib import Path
from getpass import getpass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


"""
16.1 — Configure the analysis and connect to PostgreSQL.

I organized the customer analytics outputs in a dedicated directory.
The existing ARGUS PostgreSQL database provides the transaction
history used throughout this phase.
"""

output_dir = Path("reports/customer_analytics")
output_dir.mkdir(parents=True, exist_ok=True)

password = getpass("PostgreSQL password: ")

url = URL.create(
    "postgresql+psycopg",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="argus_db"
)

engine = create_engine(url)


"""
16.2 — Load household basket-level transactions.

I aggregated individual transaction lines into shopping baskets,
preserving household identifiers, purchase timing, basket revenue,
and product variety.

Basket-level aggregation prevents individual product lines from
being mistaken for separate customer purchases.
"""

query = """
SELECT
    household_key,
    basket_id,
    MIN(day) AS purchase_day,
    MIN(week_no) AS week_no,
    SUM(sales_value) AS basket_revenue,
    COUNT(DISTINCT product_id) AS distinct_products
FROM argus.fact_transactions
WHERE household_key IS NOT NULL
  AND basket_id IS NOT NULL
GROUP BY household_key, basket_id
ORDER BY household_key, purchase_day, basket_id
"""

with engine.connect() as conn:
    baskets = pd.read_sql(text(query), conn)

engine.dispose()

numeric_cols = [
    "purchase_day",
    "week_no",
    "basket_revenue",
    "distinct_products"
]

for col in numeric_cols:
    baskets[col] = pd.to_numeric(
        baskets[col],
        errors="coerce"
    )

baskets = baskets.dropna(
    subset=[
        "household_key",
        "basket_id",
        "purchase_day",
        "week_no",
        "basket_revenue"
    ]
)

baskets["purchase_day"] = baskets["purchase_day"].astype(int)
baskets["week_no"] = baskets["week_no"].astype(int)

if baskets.empty:
    raise ValueError("No valid basket records were returned.")

print(
    f"Loaded {len(baskets):,} baskets "
    f"from {baskets['household_key'].nunique():,} households."
)


"""
16.3 — Build household purchasing profiles.

I summarized each household's observed shopping history, including
total spending, purchase frequency, average basket value, product
variety, and the length of its observed purchasing period.

Recency is measured relative to the final recorded transaction day,
while customer tenure represents the interval between the first and
last observed purchases.
"""

max_day = baskets["purchase_day"].max()

households = (
    baskets.groupby("household_key")
    .agg(
        first_purchase_day=("purchase_day", "min"),
        last_purchase_day=("purchase_day", "max"),
        total_baskets=("basket_id", "nunique"),
        total_revenue=("basket_revenue", "sum"),
        avg_basket_value=("basket_revenue", "mean"),
        active_weeks=("week_no", "nunique"),
        avg_products_per_basket=("distinct_products", "mean")
    )
    .reset_index()
)

households["observed_tenure_days"] = (
    households["last_purchase_day"]
    - households["first_purchase_day"]
)

households["recency_days"] = (
    max_day - households["last_purchase_day"]
)

households["baskets_per_active_week"] = (
    households["total_baskets"]
    / households["active_weeks"].replace(0, np.nan)
)

households["historical_customer_value"] = (
    households["total_revenue"]
)


"""
16.4 — Analyze repeat purchasing behavior.

I classified households according to their observed basket counts
and calculated the proportion making multiple purchases.

Repeat purchasing is measured within the available transaction
history rather than across a customer's entire lifetime.
"""

households["repeat_customer"] = (
    households["total_baskets"] >= 2
)

repeat_rate = (
    households["repeat_customer"].mean() * 100
)

households["purchase_frequency_group"] = pd.cut(
    households["total_baskets"],
    bins=[0, 1, 5, 20, 50, np.inf],
    labels=[
        "1 basket",
        "2–5 baskets",
        "6–20 baskets",
        "21–50 baskets",
        "51+ baskets"
    ]
)

frequency_summary = (
    households.groupby(
        "purchase_frequency_group",
        observed=True
    )
    .agg(
        households=("household_key", "count"),
        total_revenue=("total_revenue", "sum"),
        avg_customer_value=("total_revenue", "mean")
    )
    .reset_index()
)

frequency_summary["household_share_pct"] = (
    100
    * frequency_summary["households"]
    / len(households)
)


"""
16.5 — Measure cohort-based customer retention.

I grouped households into cohorts according to their first observed
purchase week and measured subsequent shopping activity relative to
that starting point.

Cohort age represents the number of weeks elapsed since a household's
first recorded purchase:

Cohort age = Purchase week - First observed purchase week

For example, a household first observed in week 10 has a cohort age
of 0 in week 10, 1 in week 11, and 4 in week 14.

This alignment makes it possible to compare households that entered
the observed dataset at different times using the same elapsed-week
reference.

Retention is calculated as the proportion of eligible households
that made at least one purchase at a specific cohort age.

The analysis reports retention at weeks 1, 4, 8, and 12.

Retention is period-specific, not continuous. A household may skip
earlier weeks and still count as retained when it purchases again
at a later cohort age. Therefore, retention percentages are not
required to decrease over time.

Cohorts are included only when the dataset contains enough weeks
to observe the requested cohort age, avoiding incomplete follow-up.

The first recorded purchase does not necessarily represent actual
customer acquisition because earlier purchasing history is unknown.

"""

first_weeks = (
    baskets.groupby("household_key")["week_no"]
    .min()
    .rename("cohort_week")
)

cohort_data = baskets.merge(
    first_weeks,
    on="household_key",
    how="left"
)

cohort_data["cohort_age"] = (
    cohort_data["week_no"]
    - cohort_data["cohort_week"]
)

cohort_activity = (
    cohort_data[
        ["household_key", "cohort_week", "cohort_age"]
    ]
    .drop_duplicates()
)

cohort_sizes = (
    first_weeks.value_counts()
    .rename_axis("cohort_week")
    .rename("cohort_size")
)

max_week = baskets["week_no"].max()

retention_rows = []

for cohort_week, cohort_size in cohort_sizes.items():

    observable_weeks = max_week - cohort_week

    cohort_subset = cohort_activity[
        cohort_activity["cohort_week"] == cohort_week
    ]

    for age in range(observable_weeks + 1):

        retained = (
            cohort_subset[
                cohort_subset["cohort_age"] == age
            ]["household_key"].nunique()
        )

        retention_rows.append({
            "cohort_week": cohort_week,
            "cohort_age": age,
            "cohort_size": cohort_size,
            "retained_households": retained,
            "retention_rate": (
                retained / cohort_size
                if cohort_size > 0 else np.nan
            )
        })

retention = pd.DataFrame(retention_rows)

retention_pivot = retention.pivot(
    index="cohort_week",
    columns="cohort_age",
    values="retention_rate"
)

retention_pivot = retention_pivot.sort_index()

retention_summary = (
    retention[retention["cohort_age"].isin([1, 4, 8, 12])]
    .groupby("cohort_age")
    .apply(
        lambda group: pd.Series({
            "eligible_households": group["cohort_size"].sum(),
            "retained_households": group["retained_households"].sum(),
            "weighted_retention_rate": (
                group["retained_households"].sum()
                / group["cohort_size"].sum()
            )
        }),
        include_groups=False
    )
    .reset_index()
)


"""
16.6 — Analyze historical customer value.

I ranked households by total observed revenue to identify
high-value customers and examine spending concentration.

Customer value represents historical revenue contribution.
It does not incorporate gross margin, acquisition costs,
retention costs, or future purchasing behavior.
"""

households = households.sort_values(
    "total_revenue",
    ascending=False
).reset_index(drop=True)

households["revenue_rank"] = (
    np.arange(1, len(households) + 1)
)

households["revenue_percentile"] = (
    households["revenue_rank"] / len(households)
)

top_10_count = max(
    1,
    int(np.ceil(len(households) * 0.10))
)

top_20_count = max(
    1,
    int(np.ceil(len(households) * 0.20))
)

total_revenue = households["total_revenue"].sum()

top_10_revenue_share = (
    100
    * households.head(top_10_count)["total_revenue"].sum()
    / total_revenue
)

top_20_revenue_share = (
    100
    * households.head(top_20_count)["total_revenue"].sum()
    / total_revenue
)

households["customer_value_tier"] = np.select(
    [
        households["revenue_percentile"] <= 0.10,
        households["revenue_percentile"] <= 0.30,
        households["revenue_percentile"] <= 0.60
    ],
    [
        "Top 10%",
        "Next 20%",
        "Middle 30%"
    ],
    default="Bottom 40%"
)

value_summary = (
    households.groupby("customer_value_tier")
    .agg(
        households=("household_key", "count"),
        revenue=("total_revenue", "sum"),
        avg_customer_value=("total_revenue", "mean")
    )
    .reset_index()
)

value_summary["revenue_share_pct"] = (
    100 * value_summary["revenue"] / total_revenue
)


"""
16.7 — Identify changes in recent customer engagement.

I compared purchasing activity across the final two four-week
periods of the observed dataset.

Households were classified as increasing, declining, stable,
or recently inactive based on their basket frequency.

These categories describe recent purchasing patterns rather than
predicting future churn.
"""

recent_end = max_week
recent_start = recent_end - 3

previous_end = recent_start - 1
previous_start = previous_end - 3

previous_activity = (
    baskets[
        baskets["week_no"].between(
            previous_start, previous_end
        )
    ]
    .groupby("household_key")
    .agg(previous_4w_baskets=("basket_id", "nunique"))
)

current_activity = (
    baskets[
        baskets["week_no"].between(
            recent_start, recent_end
        )
    ]
    .groupby("household_key")
    .agg(current_4w_baskets=("basket_id", "nunique"))
)

engagement = households[
    ["household_key", "total_revenue", "total_baskets"]
].merge(
    previous_activity,
    on="household_key",
    how="left"
).merge(
    current_activity,
    on="household_key",
    how="left"
)

engagement[
    ["previous_4w_baskets", "current_4w_baskets"]
] = engagement[
    ["previous_4w_baskets", "current_4w_baskets"]
].fillna(0)

engagement["basket_change"] = (
    engagement["current_4w_baskets"]
    - engagement["previous_4w_baskets"]
)

engagement["engagement_status"] = np.select(
    [
        engagement["current_4w_baskets"] == 0,
        engagement["basket_change"] > 0,
        engagement["basket_change"] < 0
    ],
    [
        "Recently Inactive",
        "Increasing",
        "Declining"
    ],
    default="Stable"
)

engagement_summary = (
    engagement.groupby("engagement_status")
    .agg(
        households=("household_key", "count"),
        historical_revenue=("total_revenue", "sum"),
        avg_total_baskets=("total_baskets", "mean")
    )
    .reset_index()
)

engagement_summary["household_share_pct"] = (
    100
    * engagement_summary["households"]
    / len(engagement)
)


"""
16.8 — Calculate customer concentration and summary metrics.

I consolidated key customer analytics measures, including repeat
purchasing, average household revenue, purchase frequency, and
revenue concentration.

The resulting metrics provide a business-level view of the
retailer's observed customer base.
"""

summary_metrics = {
    "households": len(households),
    "baskets": len(baskets),
    "total_revenue": total_revenue,
    "avg_customer_value": households["total_revenue"].mean(),
    "median_customer_value": households["total_revenue"].median(),
    "avg_baskets_per_household": households["total_baskets"].mean(),
    "repeat_purchase_rate_pct": repeat_rate,
    "top_10_revenue_share_pct": top_10_revenue_share,
    "top_20_revenue_share_pct": top_20_revenue_share,
    "avg_recency_days": households["recency_days"].mean()
}


"""
16.9 — Export consolidated customer analytics results.

I organized the household profiles, cohort retention, purchasing
frequency, customer value, and engagement classifications into
one Excel workbook.

These datasets can be reused in Tableau and the final ARGUS
Jupyter notebook without creating numerous separate CSV files.
"""

with pd.ExcelWriter(
    output_dir / "16_customer_analytics_results.xlsx",
    engine="openpyxl"
) as writer:

    pd.DataFrame([summary_metrics]).to_excel(
        writer,
        sheet_name="Summary Metrics",
        index=False
    )

    households.to_excel(
        writer,
        sheet_name="Household Profiles",
        index=False
    )

    retention_pivot.to_excel(
        writer,
        sheet_name="Cohort Retention"
    )

    retention_summary.to_excel(
        writer,
        sheet_name="Retention Summary",
        index=False
    )

    frequency_summary.to_excel(
        writer,
        sheet_name="Purchase Frequency",
        index=False
    )

    value_summary.to_excel(
        writer,
        sheet_name="Customer Value",
        index=False
    )

    engagement.to_excel(
        writer,
        sheet_name="Engagement Profiles",
        index=False
    )

    engagement_summary.to_excel(
        writer,
        sheet_name="Engagement Summary",
        index=False
    )


"""
16.10 — Visualize retention and customer value.

I created a cohort retention heatmap and a customer revenue
concentration chart.

The heatmap shows how repeat shopping changes with cohort age,
while the concentration chart illustrates how much revenue is
generated by the highest-value households.
"""

fig, ax = plt.subplots(figsize=(12, 6))

heatmap_data = retention_pivot.iloc[:, :13]

im = ax.imshow(
    heatmap_data.to_numpy(),
    aspect="auto",
    interpolation="nearest",
    vmin=0,
    vmax=1
)

ax.set_title("ARGUS — Customer Cohort Retention")
ax.set_xlabel("Weeks Since First Observed Purchase")
ax.set_ylabel("First Observed Purchase Week")

ax.set_xticks(np.arange(len(heatmap_data.columns)))
ax.set_xticklabels(heatmap_data.columns)

tick_positions = np.arange(
    0,
    len(heatmap_data.index),
    max(1, len(heatmap_data.index) // 12)
)

ax.set_yticks(tick_positions)

ax.set_yticklabels(
    heatmap_data.index[tick_positions]
)

fig.colorbar(
    im,
    ax=ax,
    label="Retention Rate"
)

plt.tight_layout()
plt.savefig(
    output_dir / "16_cohort_retention.png",
    dpi=200
)
plt.close()


fig, ax = plt.subplots(figsize=(9, 5))

cumulative_revenue = (
    households["total_revenue"].cumsum()
    / total_revenue
)

customer_share = (
    np.arange(1, len(households) + 1)
    / len(households)
)

ax.plot(
    customer_share * 100,
    cumulative_revenue * 100,
    label="Cumulative revenue"
)

ax.plot(
    [0, 100],
    [0, 100],
    linestyle="--",
    label="Equal distribution"
)

ax.set_title("ARGUS — Customer Revenue Concentration")
ax.set_xlabel("Top Households (%)")
ax.set_ylabel("Cumulative Revenue (%)")
ax.legend()

plt.tight_layout()
plt.savefig(
    output_dir / "16_customer_value_concentration.png",
    dpi=200
)
plt.close()


"""
16.11 — Generate the consolidated customer analytics report.

I summarized customer purchasing patterns, retention, historical
value, revenue concentration, and recent engagement changes.

The report distinguishes observed customer behavior from
predictive or causal conclusions, preserving the limitations
of the available transaction history.
"""

report = [
    "ARGUS — PHASE 16 ADVANCED CUSTOMER ANALYTICS REPORT",
    "",
    "CUSTOMER OVERVIEW",
    f"Unique households: {summary_metrics['households']:,}",
    f"Total baskets: {summary_metrics['baskets']:,}",
    f"Historical revenue: ${summary_metrics['total_revenue']:,.2f}",
    f"Average customer value: ${summary_metrics['avg_customer_value']:,.2f}",
    f"Median customer value: ${summary_metrics['median_customer_value']:,.2f}",
    f"Average baskets per household: {summary_metrics['avg_baskets_per_household']:.2f}",
    f"Repeat purchase rate: {summary_metrics['repeat_purchase_rate_pct']:.2f}%",
    "",
    "REVENUE CONCENTRATION",
    f"Top 10% household revenue share: {top_10_revenue_share:.2f}%",
    f"Top 20% household revenue share: {top_20_revenue_share:.2f}%",
    "",
    "COHORT RETENTION",
    retention_summary.round(4).to_string(index=False),
    "",
    "PURCHASE FREQUENCY",
    frequency_summary.round(2).to_string(index=False),
    "",
    "CUSTOMER VALUE TIERS",
    value_summary.round(2).to_string(index=False),
    "",
    "RECENT CUSTOMER ENGAGEMENT",
    engagement_summary.round(2).to_string(index=False),
    "",
    "LIMITATIONS",
    "- Cohorts use first observed purchases, not verified acquisition dates.",
    "- Retention measures purchasing in specific subsequent weeks.",
    "- Historical customer value is not predictive lifetime value.",
    "- Revenue is not equivalent to profit or customer contribution margin.",
    "- Engagement classifications are descriptive rather than predictive.",
    "- Customer behavior outside the observed dataset is unavailable."
]

report_text = "\n".join(report)

(output_dir / "16_customer_analytics_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)
print(f"\nFiles saved to: {output_dir.resolve()}")
