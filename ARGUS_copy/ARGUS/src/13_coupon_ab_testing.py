
"""
PHASE 13 — A/B Testing and Coupon Experimentation

I used historical ARGUS transactions to compare coupon-discounted
and non-discounted shopping baskets.

I also simulated a randomized experiment to demonstrate how I would
evaluate a coupon promotion if treatment assignments were available.

I kept the observational findings separate from simulated results
because the historical data do not establish random assignment.
"""

from pathlib import Path
from getpass import getpass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


"""
13.1 — Connect to PostgreSQL and load basket-level transactions.

I aggregated transaction lines into baskets so each basket contributes
one spending observation. I also identified baskets where a coupon
discount was recorded.
"""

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

output_dir = Path("reports/experimentation")
output_dir.mkdir(parents=True, exist_ok=True)

query = """
SELECT
    basket_id,
    household_key,
    SUM(sales_value) AS basket_value,
    BOOL_OR(
        COALESCE(coupon_disc, 0) <> 0
        OR COALESCE(coupon_match_disc, 0) <> 0
    ) AS coupon_used
FROM argus.fact_transactions
GROUP BY basket_id, household_key
"""

with engine.connect() as conn:
    baskets = pd.read_sql(text(query), conn)

engine.dispose()

baskets["basket_value"] = pd.to_numeric(
    baskets["basket_value"], errors="coerce"
)

baskets = baskets.dropna(
    subset=["household_key", "basket_value", "coupon_used"]
)

print(f"Loaded {len(baskets):,} baskets.")


"""
13.2 — Analyze the observed coupon and non-coupon groups.

I calculated each household's average basket value separately for
coupon and non-coupon trips.

I retained households with both types of baskets, allowing me to
compare spending within the same household rather than comparing
entirely different customer populations.

This is an observational comparison, not a randomized experiment.
"""

paired = (
    baskets.groupby(["household_key", "coupon_used"])["basket_value"]
    .mean()
    .unstack()
    .rename(columns={
        False: "control",
        True: "treatment"
    })
    .dropna()
)

if len(paired) < 2:
    raise ValueError(
        "At least two households with both basket types are required."
    )

paired["difference"] = paired["treatment"] - paired["control"]

observed_control = paired["control"].mean()
observed_treatment = paired["treatment"].mean()
observed_difference = paired["difference"].mean()

observed_lift = (
    observed_difference / observed_control * 100
    if observed_control != 0 else np.nan
)

observed_test = stats.ttest_rel(
    paired["treatment"],
    paired["control"]
)

observed_ci = stats.t.interval(
    confidence=0.95,
    df=len(paired) - 1,
    loc=observed_difference,
    scale=stats.sem(paired["difference"])
)


"""
13.3 — Simulate a randomized coupon experiment.

I used each household's historical average basket value as a
baseline for a hypothetical future shopping period.

I randomly assigned households to receive or not receive a coupon
offer. I then generated synthetic spending outcomes using a
hypothetical 8% treatment effect and random variation.

The 8% effect is an assumption for the simulation, not an estimate
of the real effect of coupons in ARGUS.

I included all assigned households in the simulated comparison.
"""

rng = np.random.default_rng(42)

households = (
    baskets.groupby("household_key")["basket_value"]
    .mean()
    .reset_index(name="baseline_spend")
)

n = len(households)

if n < 4:
    raise ValueError("Not enough households for the simulation.")

# I assigned approximately half of the households to treatment.
assignment = np.zeros(n, dtype=int)
assignment[:n // 2] = 1
rng.shuffle(assignment)

households["assigned_treatment"] = assignment

# I assumed an 8% coupon effect and 15% random spending variation.
assumed_effect = 0.08

households["simulated_spend"] = (
    households["baseline_spend"]
    * (1 + assumed_effect * households["assigned_treatment"])
    * rng.lognormal(
        mean=-0.5 * 0.15**2,
        sigma=0.15,
        size=n
    )
)

sim_control = households.loc[
    households["assigned_treatment"] == 0,
    "simulated_spend"
]

sim_treatment = households.loc[
    households["assigned_treatment"] == 1,
    "simulated_spend"
]

sim_difference = sim_treatment.mean() - sim_control.mean()

sim_lift = (
    sim_difference / sim_control.mean() * 100
    if sim_control.mean() != 0 else np.nan
)

# I used Welch's t-test to compare the independently assigned groups.
sim_test = stats.ttest_ind(
    sim_treatment,
    sim_control,
    equal_var=False
)

# I calculated a confidence interval using Welch's degrees of freedom.
v1 = sim_treatment.var(ddof=1) / len(sim_treatment)
v0 = sim_control.var(ddof=1) / len(sim_control)

sim_se = np.sqrt(v1 + v0)

welch_df = (v1 + v0)**2 / (
    v1**2 / (len(sim_treatment) - 1)
    + v0**2 / (len(sim_control) - 1)
)

sim_ci = stats.t.interval(
    confidence=0.95,
    df=welch_df,
    loc=sim_difference,
    scale=sim_se
)


"""
13.4 — Consolidate the results.

I placed both analyses in one summary so I could compare the
observed association with the simulated randomized experiment.

I kept the labels explicit to avoid interpreting the observational
difference as a causal treatment effect.
"""

results = pd.DataFrame([
    {
        "analysis": "Observed coupon comparison",
        "design": "Observational paired households",
        "sample_size": len(paired),
        "control_mean": observed_control,
        "treatment_mean": observed_treatment,
        "difference": observed_difference,
        "lift_pct": observed_lift,
        "p_value": observed_test.pvalue,
        "ci_lower": observed_ci[0],
        "ci_upper": observed_ci[1]
    },
    {
        "analysis": "Simulated randomized A/B",
        "design": "Synthetic outcomes, randomized assignment",
        "sample_size": n,
        "control_mean": sim_control.mean(),
        "treatment_mean": sim_treatment.mean(),
        "difference": sim_difference,
        "lift_pct": sim_lift,
        "p_value": sim_test.pvalue,
        "ci_lower": sim_ci[0],
        "ci_upper": sim_ci[1]
    }
])

results.to_csv(
    output_dir / "13_ab_testing_results.csv",
    index=False
)


"""
13.5 — Visualize the comparisons.

I created a simple chart showing average spending in each group.
The two analyses use different designs and populations, so I
presented them separately rather than combining their effects.
"""

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, title, control, treatment in [
    (
        axes[0],
        "Observed coupon comparison",
        observed_control,
        observed_treatment
    ),
    (
        axes[1],
        "Simulated randomized A/B",
        sim_control.mean(),
        sim_treatment.mean()
    )
]:
    ax.bar(
        ["Control", "Treatment"],
        [control, treatment]
    )
    ax.set_title(title)
    ax.set_ylabel("Average basket value ($)")
    ax.set_ylim(0, max(control, treatment) * 1.2)

    for i, value in enumerate([control, treatment]):
        ax.text(
            i,
            value,
            f"${value:,.2f}",
            ha="center",
            va="bottom"
        )

plt.tight_layout()
plt.savefig(
    output_dir / "13_ab_testing_comparison.png",
    dpi=200
)
plt.close()


"""
13.6 — Generate the final consolidated report.

I summarized the results, hypothesis tests, and limitations in
one readable text file for future use in my Jupyter notebook.
"""

def format_result(row):
    return (
        f"{row['analysis']}\n"
        f"Design: {row['design']}\n"
        f"Sample size: {row['sample_size']:,}\n"
        f"Control mean: ${row['control_mean']:,.2f}\n"
        f"Treatment mean: ${row['treatment_mean']:,.2f}\n"
        f"Mean difference: ${row['difference']:,.2f}\n"
        f"Relative lift: {row['lift_pct']:.2f}%\n"
        f"P-value: {row['p_value']:.6g}\n"
        f"95% CI for difference: "
        f"[${row['ci_lower']:,.2f}, ${row['ci_upper']:,.2f}]\n"
    )


report = (
    "ARGUS — PHASE 13 A/B TESTING REPORT\n\n"
    + "\n".join(
        format_result(row)
        for _, row in results.iterrows()
    )
    + "\nINTERPRETATION\n\n"
    + "I compared historical coupon-discounted and non-discounted "
      "baskets within households. This comparison measures an "
      "association, not a causal coupon effect.\n\n"
    + "I also simulated a randomized household-level coupon experiment "
      "using an assumed 8% treatment effect. The simulated results "
      "demonstrate experimental analysis but are not actual ARGUS "
      "promotion outcomes.\n\n"
    + "LIMITATIONS\n"
    + "- Historical coupon usage was not randomly assigned.\n"
    + "- Observed basket differences may reflect shopping-trip selection.\n"
    + "- The simulation uses synthetic outcomes and assumed parameters.\n"
    + "- The simulation measures spending, not net promotion profitability.\n"
    + "- Neither analysis establishes the real causal effect of coupons.\n"
)

report_path = output_dir / "13_ab_testing_report.txt"

report_path.write_text(report, encoding="utf-8")

print("\n" + report)
print(f"\nSaved results to: {output_dir.resolve()}")
