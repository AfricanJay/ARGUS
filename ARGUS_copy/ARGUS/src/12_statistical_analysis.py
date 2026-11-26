
from pathlib import Path
from getpass import getpass
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


"""
12.0 — CONFIGURATION AND DATA LOADING

Load existing Phase 12 outputs and connect to ARGUS.
Each household is one statistical observation.
"""

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "statistics"
OUT.mkdir(parents=True, exist_ok=True)

households = pd.read_csv(
    OUT / "12_household_analysis_data.csv"
)

paired = pd.read_csv(
    OUT / "12_3_coupon_paired_households.csv"
)

password = os.getenv("ARGUS_DB_PASSWORD") or getpass(
    "PostgreSQL password: "
)

db_url = URL.create(
    "postgresql+psycopg",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="argus_db"
)

engine = create_engine(db_url)

results = []
notes = []

def record(section, analysis, metric, value):
    results.append({
        "section": section,
        "analysis": analysis,
        "metric": metric,
        "value": value
    })

def note(message):
    notes.append(message)
    print(message)

assert households["household_key"].is_unique
assert paired["household_key"].is_unique

record("12.0", "Sample", "households", len(households))
record("12.0", "Sample", "paired_households", len(paired))


"""
12.4 — CHI-SQUARE TEST OF INDEPENDENCE

Question:
Is household coupon-discount usage associated
with RFM customer segment?

H0: Segment and coupon usage are independent.
H1: They are associated.

Calculate chi-square, p-value, degrees of freedom,
expected frequencies, and Cramer's V.
"""

with engine.connect() as conn:
    segment_exists = conn.execute(text(
        "SELECT to_regclass('argus.v_customer_segments')"
    )).scalar()

if segment_exists:
    segments = pd.read_sql(
        """
        SELECT
        household_key,
        customer_segment AS segment
        FROM argus.v_customer_segments
        """,
        engine
    )

    if not segments["household_key"].is_unique:
        raise ValueError(
            "RFM segment view has duplicate household keys."
        )

    df = households.merge(
        segments,
        on="household_key",
        how="inner",
        validate="one_to_one"
    )

    df["coupon_user"] = df["coupon_baskets"] > 0

    contingency = pd.crosstab(
        df["segment"],
        df["coupon_user"]
    )

    contingency.to_csv(
        OUT / "12_4_segment_coupon_table.csv"
    )

    if contingency.shape[0] >= 2 and contingency.shape[1] == 2:
        chi2, p, dof, expected = stats.chi2_contingency(
            contingency,
            correction=False
        )

        n = contingency.to_numpy().sum()
        k = min(contingency.shape) - 1

        cramers_v = np.sqrt(
            chi2 / (n * k)
        )

        record("12.4", "Chi-square", "chi2", chi2)
        record("12.4", "Chi-square", "p_value", p)
        record("12.4", "Chi-square", "degrees_freedom", dof)
        record("12.4", "Chi-square", "cramers_v", cramers_v)
        record(
            "12.4", "Chi-square",
            "minimum_expected_frequency",
            expected.min()
        )

        if (expected < 5).any():
            note(
                "Chi-square warning: some expected "
                "cell frequencies are below 5."
            )

        rates = contingency.div(
            contingency.sum(axis=1),
            axis=0
        ) * 100

        fig, ax = plt.subplots(figsize=(9, 5))
        image = ax.imshow(rates.to_numpy(), aspect="auto")

        ax.set_xticks(range(len(rates.columns)))
        ax.set_xticklabels(
            [str(x) for x in rates.columns]
        )
        ax.set_yticks(range(len(rates.index)))
        ax.set_yticklabels(rates.index)
        ax.set_xlabel("Coupon-discount user")
        ax.set_title(
            "Coupon Usage by RFM Segment (%)"
        )

        for i in range(rates.shape[0]):
            for j in range(rates.shape[1]):
                ax.text(
                    j, i,
                    f"{rates.iloc[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    color="white"
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(
            OUT / "12_4_segment_coupon_heatmap.png",
            dpi=200
        )
        plt.close(fig)
    else:
        note("12.4 skipped: insufficient category variation.")
else:
    note("12.4 skipped: RFM segment view not found.")


"""
12.5 — DEMOGRAPHIC SPENDING COMPARISONS

Test whether household spending differs by
available demographic categories.

Use:
- One-way ANOVA
- Kruskal-Wallis
- Eta-squared effect size

These are exploratory observational comparisons.
Only categories with at least 10 households
are included, and at least two categories
must remain.
"""

demographics = pd.read_sql(
    """
    SELECT
        household_key,
        age_desc,
        income_desc,
        household_size_desc,
        marital_status_code
    FROM argus.dim_household
    """,
    engine
)

df_demo = households.merge(
    demographics,
    on="household_key",
    how="inner",
    validate="one_to_one"
)

demographic_columns = [
    "age_desc",
    "income_desc",
    "household_size_desc",
    "marital_status_code"
]

for column in demographic_columns:
    subset = df_demo[
        ["total_spend", column]
    ].dropna().copy()

    counts = subset[column].value_counts()
    valid_categories = counts[counts >= 10].index

    subset = subset[
        subset[column].isin(valid_categories)
    ]

    if subset[column].nunique() < 2:
        note(f"12.5 skipped {column}: insufficient groups.")
        continue

    groups = [
        group["total_spend"].to_numpy()
        for _, group in subset.groupby(column)
    ]

    f_stat, anova_p = stats.f_oneway(*groups)
    h_stat, kruskal_p = stats.kruskal(*groups)

    grand_mean = subset["total_spend"].mean()

    ss_between = sum(
        len(g) * (g.mean() - grand_mean) ** 2
        for g in groups
    )

    ss_total = (
        (subset["total_spend"] - grand_mean) ** 2
    ).sum()

    eta_squared = (
        ss_between / ss_total
        if ss_total > 0 else np.nan
    )

    record("12.5", column, "anova_f", f_stat)
    record("12.5", column, "anova_p", anova_p)
    record("12.5", column, "kruskal_h", h_stat)
    record("12.5", column, "kruskal_p", kruskal_p)
    record("12.6", column, "eta_squared", eta_squared)
    record("12.5", column, "sample_size", len(subset))

    group_summary = (
        subset.groupby(column)["total_spend"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    group_summary.to_csv(
        OUT / f"12_5_{column}_spending.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.boxplot(
        groups,
        tick_labels=[
            str(name)
            for name, _ in subset.groupby(column)
        ],
        showfliers=False
    )

    ax.set_title(f"Household Spending by {column}")
    ax.set_ylabel("Total household spending ($)")
    ax.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    fig.savefig(
        OUT / f"12_5_{column}_boxplot.png",
        dpi=200
    )
    plt.close(fig)


"""
12.6 — EFFECT SIZE SUMMARY

Cohen's dz from Phase 12.3 measures the
standardized paired coupon difference.

Eta-squared from 12.5 measures the share
of observed spending variation attributable
to between-group differences.

Cramer's V from 12.4 measures association
between categorical variables.

All are association measures, not causal effects.
"""

differences = paired["difference"].dropna().to_numpy()

if len(differences) < 2:
    raise ValueError("Insufficient paired differences.")

cohens_dz = (
    differences.mean() / differences.std(ddof=1)
)

record("12.6", "Coupon comparison", "cohens_dz", cohens_dz)


"""
12.7 — BOOTSTRAP SENSITIVITY ANALYSIS

Resample households 10,000 times to estimate
the uncertainty of the mean coupon difference.

Resampling is performed at household level
rather than basket level.
"""

rng = np.random.default_rng(42)

bootstrap_means = np.empty(10000)

for i in range(10000):
    sample = rng.choice(
        differences,
        size=len(differences),
        replace=True
    )
    bootstrap_means[i] = sample.mean()

lower, upper = np.percentile(
    bootstrap_means,
    [2.5, 97.5]
)

record("12.7", "Bootstrap", "mean_difference",
       differences.mean())
record("12.7", "Bootstrap", "ci_lower", lower)
record("12.7", "Bootstrap", "ci_upper", upper)

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(bootstrap_means, bins=45)
ax.axvline(lower, linestyle="--", label="95% lower")
ax.axvline(upper, linestyle="--", label="95% upper")
ax.set_title("Bootstrap Distribution of Mean Difference")
ax.set_xlabel("Mean paired difference ($)")
ax.set_ylabel("Bootstrap samples")
ax.legend()

fig.tight_layout()
fig.savefig(
    OUT / "12_7_bootstrap_distribution.png",
    dpi=200
)
plt.close(fig)


"""
12.8 — HOUSEHOLD SPENDING REGRESSION

Outcome:
Log-transformed average basket value.

Predictors:
- Coupon-discount basket share
- Log basket count
- Observed purchasing tenure

Use heteroskedasticity-robust HC3 standard
errors for inference.

This is an explanatory association model,
not a causal model or validated forecast.
"""

regression_df = households[
    [
        "avg_basket_value",
        "coupon_basket_share",
        "basket_count",
        "observed_tenure_days"
    ]
].dropna().copy()

regression_df = regression_df[
    (regression_df["avg_basket_value"] > 0)
    & (regression_df["basket_count"] > 0)
]

regression_df["log_avg_basket"] = np.log(
    regression_df["avg_basket_value"]
)

regression_df["log_basket_count"] = np.log1p(
    regression_df["basket_count"]
)

model = smf.ols(
    formula=(
        "log_avg_basket ~ coupon_basket_share "
        "+ log_basket_count "
        "+ observed_tenure_days"
    ),
    data=regression_df
).fit(cov_type="HC3")

record("12.8", "Regression", "r_squared", model.rsquared)
record("12.8", "Regression", "adjusted_r_squared",
       model.rsquared_adj)
record("12.8", "Regression", "sample_size", model.nobs)

for variable in model.params.index:
    record(
        "12.8",
        f"Coefficient: {variable}",
        "estimate",
        model.params[variable]
    )
    record(
        "12.8",
        f"Coefficient: {variable}",
        "p_value",
        model.pvalues[variable]
    )

with open(
    OUT / "12_8_regression_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(model.summary().as_text())


"""
12.9 — REGRESSION DIAGNOSTICS

Inspect residual behavior and test for
heteroskedasticity using Breusch-Pagan.

The diagnostic p-value is exploratory.
Residual plots help identify misspecification.
"""

bp = het_breuschpagan(
    model.resid,
    model.model.exog
)

record("12.9", "Breusch-Pagan", "lm_statistic", bp[0])
record("12.9", "Breusch-Pagan", "p_value", bp[1])

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(
    model.fittedvalues,
    model.resid,
    alpha=0.3,
    s=12
)

ax.axhline(0, linestyle="--")
ax.set_title("Regression Residuals vs Fitted Values")
ax.set_xlabel("Fitted log average basket value")
ax.set_ylabel("Residual")

fig.tight_layout()
fig.savefig(
    OUT / "12_9_regression_diagnostics.png",
    dpi=200
)
plt.close(fig)


"""
12.10 — CONSOLIDATED REPORTING

Save all statistical results to one CSV
and a readable text report.

Include the existing Phase 12.3 results.
Print a compact statistical summary.
"""

previous_path = OUT / "12_3_coupon_hypothesis_results.csv"

if previous_path.exists():
    previous = pd.read_csv(previous_path).iloc[0]

    for metric, value in previous.items():
        record("12.3", "Coupon paired test", metric, value)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUT / "12_consolidated_statistical_results.csv",
    index=False
)

report_lines = [
    "ARGUS — PHASE 12 STATISTICAL REPORT",
    "",
    f"Households analyzed: {len(households):,}",
    f"Eligible paired households: {len(paired):,}",
    "",
    "STATISTICAL RESULTS",
    results_df.to_string(index=False),
    "",
    "NOTES AND LIMITATIONS",
    *notes,
    "",
    "Statistical significance does not imply causation.",
    "Coupon usage and campaign exposure are observational.",
    "Demographic coverage is limited to available records.",
    "Multiple exploratory tests were performed.",
    "P-values are not adjusted for multiple comparisons.",
    "Results may not generalize beyond the observed panel."
]

report_text = "\n".join(report_lines)

(OUT / "12_consolidated_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\nARGUS PHASE 12 — CONSOLIDATED RESULTS")
print(results_df.to_string(index=False))
print("\nAll available analyses completed.")
print(f"Results saved to: {OUT}")
