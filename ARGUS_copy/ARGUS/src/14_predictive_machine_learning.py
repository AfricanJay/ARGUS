
"""
PHASE 14 — INDUSTRY-QUALITY PREDICTIVE MACHINE LEARNING

I developed a household inactivity prediction system using historical
ARGUS retail transactions.

Purchasing behavior from the previous eight weeks was used to predict
whether a household would make no purchases during the next four weeks.

Three classification algorithms were compared, with model selection
based on validation data and final evaluation conducted on a separate
future test set.

The analysis also covers probability calibration, customer outreach
performance, and feature importance before saving the selected model.
"""

from pathlib import Path
from getpass import getpass
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance


"""
14.1 — Configure the project and connect to PostgreSQL.

I kept the database connection and output paths together to make the
analysis easier to maintain and rerun without changing multiple
sections of the script.
"""

RANDOM_STATE = 42
OBS_WEEKS = 8
FUTURE_WEEKS = 4
STEP_WEEKS = 4
OUTREACH_CAPACITY = 200

output_dir = Path("reports/machine_learning")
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
14.2 — Load and aggregate retail transactions.

I aggregated transaction lines into household-week records, retaining
purchasing frequency, revenue, product variety, and coupon-discount
activity as the foundation for feature engineering.
"""

query = """
WITH basket_data AS (
    SELECT
        household_key,
        week_no,
        basket_id,
        SUM(sales_value) AS basket_revenue,
        COUNT(DISTINCT product_id) AS product_count,
        BOOL_OR(
            COALESCE(coupon_disc, 0) <> 0
            OR COALESCE(coupon_match_disc, 0) <> 0
        ) AS coupon_used
    FROM argus.fact_transactions
    GROUP BY household_key, week_no, basket_id
)
SELECT
    household_key,
    week_no,
    COUNT(*) AS baskets,
    SUM(basket_revenue) AS revenue,
    SUM(product_count) AS products,
    SUM(coupon_used::integer) AS coupon_baskets
FROM basket_data
GROUP BY household_key, week_no
ORDER BY household_key, week_no
"""

with engine.connect() as conn:
    weekly = pd.read_sql(text(query), conn)

engine.dispose()

weekly["week_no"] = weekly["week_no"].astype(int)

numeric_cols = [
    "baskets", "revenue", "products", "coupon_baskets"
]

for col in numeric_cols:
    weekly[col] = pd.to_numeric(
        weekly[col], errors="coerce"
    ).fillna(0)

if weekly.empty:
    raise ValueError("No transaction data was returned.")

print(
    f"Loaded {len(weekly):,} household-week records "
    f"from {weekly['household_key'].nunique():,} households."
)


"""
14.3 — Engineer historical customer features.

I created prediction snapshots at four-week intervals, using only
purchasing information available up to each cutoff week.

The following four weeks were reserved for determining whether a
household became inactive. Households with previous purchases remained
eligible even when they had no transactions in the recent observation
window.

Additional features capture changes in spending between the earlier
and later halves of the eight-week observation period.
"""

min_week = int(weekly["week_no"].min())
max_week = int(weekly["week_no"].max())

snapshots = []

for cutoff in range(
    min_week + OBS_WEEKS - 1,
    max_week - FUTURE_WEEKS + 1,
    STEP_WEEKS
):

    history = weekly[weekly["week_no"] <= cutoff]

    recent = history[
        history["week_no"] > cutoff - OBS_WEEKS
    ]

    earlier_half = recent[
        recent["week_no"] <= cutoff - 4
    ]

    later_half = recent[
        recent["week_no"] > cutoff - 4
    ]

    future = weekly[
        (weekly["week_no"] > cutoff)
        & (weekly["week_no"] <= cutoff + FUTURE_WEEKS)
    ]

    eligible = history.groupby("household_key").agg(
        first_week=("week_no", "min"),
        last_week=("week_no", "max")
    )

    recent_features = recent.groupby("household_key").agg(
        baskets_8w=("baskets", "sum"),
        revenue_8w=("revenue", "sum"),
        products_8w=("products", "sum"),
        coupon_baskets_8w=("coupon_baskets", "sum"),
        active_weeks_8w=("week_no", "nunique")
    )

    earlier_spend = earlier_half.groupby(
        "household_key"
    )["revenue"].sum()

    later_spend = later_half.groupby(
        "household_key"
    )["revenue"].sum()

    frame = eligible.join(recent_features, how="left")

    feature_cols = [
        "baskets_8w",
        "revenue_8w",
        "products_8w",
        "coupon_baskets_8w",
        "active_weeks_8w"
    ]

    frame[feature_cols] = frame[feature_cols].fillna(0)

    frame["spend_earlier_4w"] = (
        earlier_spend.reindex(frame.index).fillna(0)
    )

    frame["spend_later_4w"] = (
        later_spend.reindex(frame.index).fillna(0)
    )

    frame["spend_change_4w"] = (
        frame["spend_later_4w"]
        - frame["spend_earlier_4w"]
    )

    frame["recency_weeks"] = cutoff - frame["last_week"]

    frame["tenure_weeks"] = (
        cutoff - frame["first_week"] + 1
    )

    frame["avg_basket_value_8w"] = (
        frame["revenue_8w"]
        / frame["baskets_8w"].replace(0, np.nan)
    ).fillna(0)

    frame["coupon_share_8w"] = (
        frame["coupon_baskets_8w"]
        / frame["baskets_8w"].replace(0, np.nan)
    ).fillna(0)

    future_buyers = set(future["household_key"])

    frame["inactive_next_4w"] = (
        ~frame.index.isin(future_buyers)
    ).astype(int)

    frame["cutoff_week"] = cutoff
    frame["household_key"] = frame.index

    snapshots.append(frame.reset_index(drop=True))

if not snapshots:
    raise ValueError("Not enough weeks to create snapshots.")

dataset = pd.concat(snapshots, ignore_index=True)

features = [
    "baskets_8w",
    "revenue_8w",
    "products_8w",
    "coupon_baskets_8w",
    "active_weeks_8w",
    "spend_earlier_4w",
    "spend_later_4w",
    "spend_change_4w",
    "recency_weeks",
    "tenure_weeks",
    "avg_basket_value_8w",
    "coupon_share_8w"
]


"""
14.4 — Create chronological train, validation, and test sets.

I divided the prediction snapshots into three chronological periods:
older observations for training, intermediate observations for model
validation, and the most recent observations for final testing.

A four-week separation ensures that training labels are fully
observed before the next evaluation period begins. Model selection
uses validation results, leaving the test set untouched until the
final evaluation.
"""

cutoffs = sorted(dataset["cutoff_week"].unique())

if len(cutoffs) < 9:
    raise ValueError(
        "Not enough snapshots for train/validation/test splitting."
    )

n_cutoffs = len(cutoffs)

test_start = int(np.floor(n_cutoffs * 0.80))
val_start = int(np.floor(n_cutoffs * 0.60))

validation_cutoffs = cutoffs[val_start:test_start]
test_cutoffs = cutoffs[test_start:]

first_val = min(validation_cutoffs)
first_test = min(test_cutoffs)

train_cutoffs = [
    c for c in cutoffs[:val_start]
    if c + FUTURE_WEEKS <= first_val
]

validation_cutoffs = [
    c for c in validation_cutoffs
    if c + FUTURE_WEEKS <= first_test
]

train = dataset[
    dataset["cutoff_week"].isin(train_cutoffs)
].copy()

validation = dataset[
    dataset["cutoff_week"].isin(validation_cutoffs)
].copy()

test = dataset[
    dataset["cutoff_week"].isin(test_cutoffs)
].copy()

if min(len(train), len(validation), len(test)) == 0:
    raise ValueError("One of the chronological splits is empty.")

X_train = train[features]
y_train = train["inactive_next_4w"]

X_val = validation[features]
y_val = validation["inactive_next_4w"]

X_test = test[features]
y_test = test["inactive_next_4w"]

for name, target in [
    ("training", y_train),
    ("validation", y_val),
    ("testing", y_test)
]:
    if target.nunique() < 2:
        raise ValueError(
            f"The {name} set contains only one target class."
        )

print("\nChronological data split:")
print(f"Training: {len(train):,} observations")
print(f"Validation: {len(validation):,} observations")
print(f"Testing: {len(test):,} observations")


"""
14.5 — Train and compare three machine learning algorithms.

I trained logistic regression, random forest, and gradient boosting
using the same training observations for a consistent comparison.

Performance was measured on the validation set, with PR-AUC used as
the primary model-selection metric. The model achieving the highest
validation PR-AUC was selected for final testing.
"""

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=10,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE
        ))
    ])
}

validation_results = []
fitted_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    validation_results.append({
        "model": name,
        "validation_pr_auc": average_precision_score(
            y_val, probabilities
        ),
        "validation_roc_auc": roc_auc_score(
            y_val, probabilities
        ),
        "validation_brier": brier_score_loss(
            y_val, probabilities
        )
    })

    fitted_models[name] = model

validation_metrics = pd.DataFrame(
    validation_results
).sort_values(
    "validation_pr_auc", ascending=False
)

best_name = validation_metrics.iloc[0]["model"]

print(f"\nSelected model: {best_name}")


"""
14.6 — Evaluate the selected model on unseen test data.

I evaluated the selected classifier against the held-out test period,
calculating accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and
Brier score.

Predicted probabilities were converted into classifications using
a fixed threshold of 0.50. The test results were reserved for final
assessment rather than further model selection.
"""

best_model = fitted_models[best_name]

test_probs = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_probs >= 0.50).astype(int)

test_metrics = {
    "model": best_name,
    "accuracy": accuracy_score(y_test, test_pred),
    "precision": precision_score(
        y_test, test_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_pred, zero_division=0
    ),
    "f1": f1_score(
        y_test, test_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_probs),
    "pr_auc": average_precision_score(
        y_test, test_probs
    ),
    "brier_score": brier_score_loss(
        y_test, test_probs
    )
}


"""
14.7 — Evaluate customer outreach performance.

I evaluated how effectively the model could prioritize households
under an assumed outreach capacity of 200 customers per prediction
period.

Households were ranked by predicted inactivity probability within
each test snapshot. Precision@K, Recall@K, and Lift@K were calculated
to assess the usefulness of the highest-risk predictions for
customer retention planning.
"""

outreach_rows = []

scored = test[
    ["household_key", "cutoff_week", "inactive_next_4w"]
].copy()

scored["risk_probability"] = test_probs

for cutoff, group in scored.groupby("cutoff_week"):

    ranked = group.sort_values(
        "risk_probability", ascending=False
    )

    k = min(OUTREACH_CAPACITY, len(ranked))
    top = ranked.head(k)

    total_inactive = group["inactive_next_4w"].sum()
    found_inactive = top["inactive_next_4w"].sum()

    precision_at_k = found_inactive / k

    recall_at_k = (
        found_inactive / total_inactive
        if total_inactive > 0 else np.nan
    )

    base_rate = group["inactive_next_4w"].mean()

    lift_at_k = (
        precision_at_k / base_rate
        if base_rate > 0 else np.nan
    )

    outreach_rows.append({
        "cutoff_week": cutoff,
        "households": len(group),
        "contacted": k,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "lift_at_k": lift_at_k
    })

outreach = pd.DataFrame(outreach_rows)


"""
14.8 — Examine probability calibration and feature importance.

I assessed probability calibration by comparing predicted inactivity
probabilities with observed inactivity rates across probability bins.

Permutation importance was then used to estimate how much each
feature contributed to the model's ability to distinguish active
from inactive households. These importance values describe model
reliance rather than causal relationships.
"""

fraction_positive, mean_predicted = calibration_curve(
    y_test,
    test_probs,
    n_bins=10,
    strategy="quantile"
)

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=5,
    scoring="roc_auc",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

feature_importance = pd.DataFrame({
    "feature": features,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
}).sort_values(
    "importance_mean", ascending=False
)


"""
14.9 — Save the model and analytical results.

I saved the selected model pipeline for reuse in future prediction
tasks, along with metadata describing the observation window,
prediction horizon, features, and classification threshold.

Validation results, final test metrics, outreach performance,
feature importance, and household-level predictions were exported
to a single Excel workbook.
"""

model_path = output_dir / "14_inactivity_model.joblib"

joblib.dump(best_model, model_path)

metadata = {
    "selected_model": best_name,
    "features": features,
    "observation_weeks": OBS_WEEKS,
    "prediction_weeks": FUTURE_WEEKS,
    "classification_threshold": 0.50,
    "outreach_capacity": OUTREACH_CAPACITY,
    "random_state": RANDOM_STATE
}

(output_dir / "14_model_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

scored["predicted_inactive"] = (
    scored["risk_probability"] >= 0.50
).astype(int)

with pd.ExcelWriter(
    output_dir / "14_machine_learning_results.xlsx",
    engine="openpyxl"
) as writer:

    validation_metrics.to_excel(
        writer,
        sheet_name="Validation Models",
        index=False
    )

    pd.DataFrame([test_metrics]).to_excel(
        writer,
        sheet_name="Final Test Metrics",
        index=False
    )

    outreach.to_excel(
        writer,
        sheet_name="Outreach Performance",
        index=False
    )

    feature_importance.to_excel(
        writer,
        sheet_name="Feature Importance",
        index=False
    )

    scored.to_excel(
        writer,
        sheet_name="Household Predictions",
        index=False
    )


"""
14.10 — Generate evaluation charts.

I created visualizations to examine classification performance,
probability calibration, and the importance of individual features.

The confusion matrix, ROC curve, calibration plot, and feature
importance chart were saved separately for use in Tableau and
the final ARGUS Jupyter notebook.
"""

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_pred,
    display_labels=["Active", "Inactive"],
    ax=ax,
    colorbar=False
)

ax.set_title(f"Confusion Matrix — {best_name}")

plt.tight_layout()
plt.savefig(
    output_dir / "14_confusion_matrix.png",
    dpi=200
)
plt.close()


fig, ax = plt.subplots(figsize=(7, 5))

RocCurveDisplay.from_predictions(
    y_test,
    test_probs,
    ax=ax,
    name=best_name
)

ax.set_title("Customer Inactivity — ROC Curve")

plt.tight_layout()
plt.savefig(
    output_dir / "14_roc_curve.png",
    dpi=200
)
plt.close()


fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label=best_name
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed inactivity rate")
ax.set_title("Probability Calibration")
ax.legend()

plt.tight_layout()
plt.savefig(
    output_dir / "14_calibration.png",
    dpi=200
)
plt.close()


fig, ax = plt.subplots(figsize=(9, 6))

top_features = feature_importance.head(10).iloc[::-1]

ax.barh(
    top_features["feature"],
    top_features["importance_mean"]
)

ax.set_xlabel("Mean decrease in ROC-AUC")
ax.set_title("Permutation Feature Importance")

plt.tight_layout()
plt.savefig(
    output_dir / "14_feature_importance.png",
    dpi=200
)
plt.close()


"""
14.11 — Produce one consolidated analytical report.

I consolidated the modeling setup, chronological data split,
validation comparison, final test performance, and customer
outreach metrics into a single report.

The report also includes the most influential predictive features
and the limitations that should be considered when interpreting
the results or applying the model to future customer activity.
"""

report = [
    "ARGUS — PHASE 14 MACHINE LEARNING REPORT",
    "",
    "BUSINESS OBJECTIVE",
    "Predict households with no purchases in the next four weeks.",
    "",
    "DATASET",
    f"Unique households: {weekly['household_key'].nunique():,}",
    f"Prediction observations: {len(dataset):,}",
    f"Training observations: {len(train):,}",
    f"Validation observations: {len(validation):,}",
    f"Testing observations: {len(test):,}",
    f"Training inactivity rate: {y_train.mean():.2%}",
    f"Validation inactivity rate: {y_val.mean():.2%}",
    f"Testing inactivity rate: {y_test.mean():.2%}",
    "",
    "VALIDATION MODEL COMPARISON",
    validation_metrics.round(4).to_string(index=False),
    "",
    f"SELECTED MODEL: {best_name}",
    "",
    "FINAL TEST PERFORMANCE",
    pd.DataFrame([test_metrics]).round(4).to_string(index=False),
    "",
    "OUTREACH PERFORMANCE",
    outreach.round(4).to_string(index=False),
    "",
    "TOP PREDICTIVE FEATURES",
    feature_importance.head(10).round(4).to_string(index=False),
    "",
    "LIMITATIONS",
    "- I used historical transactions rather than experimental data.",
    "- I evaluated future periods using chronological splits.",
    "- Some households appear in multiple prediction snapshots.",
    "- The model predicts inactivity, not response to retention offers.",
    "- I used a fixed 0.50 classification threshold.",
    "- I have not established causal relationships.",
    "- Real deployment would require monitoring and retraining."
]

report_text = "\n".join(report)

(output_dir / "14_machine_learning_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)
print(f"\nFiles saved to: {output_dir.resolve()}")
