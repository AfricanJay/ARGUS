
"""
PHASE 15 — TIME-SERIES FORECASTING

I developed a weekly retail revenue forecasting framework using
historical ARGUS transactions.

Four forecasting approaches were compared using rolling-origin
backtesting, with the most recent eight weeks reserved for an
independent final evaluation.

The selected model was subsequently fitted to the full historical
series to generate an eight-week forward revenue forecast.

Forecast accuracy, uncertainty, and business implications are
summarized in one consolidated report.
"""

from pathlib import Path
from getpass import getpass
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


"""
15.1 — Configure the forecasting experiment.

I defined an eight-week forecasting horizon, a final eight-week
holdout period, and expanding-window backtesting.

The minimum training history provides enough observations to
estimate relatively simple forecasting models without using
future information.
"""

FORECAST_HORIZON = 8
TEST_WEEKS = 8
MIN_TRAIN_WEEKS = 52
BACKTEST_STEP = 4

output_dir = Path("reports/forecasting")
output_dir.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="statsmodels"
)


"""
15.2 — Load weekly retail revenue from PostgreSQL.

I aggregated transaction sales into weekly revenue totals using
the relative week numbers provided by the ARGUS dataset.

Missing weeks are represented as zero revenue, while duplicate
weekly records are prevented through SQL aggregation.

The source contains relative weeks rather than calendar dates,
so forecasts will be reported by week number.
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

query = """
SELECT
    week_no,
    SUM(sales_value) AS weekly_revenue,
    COUNT(DISTINCT basket_id) AS baskets,
    COUNT(DISTINCT household_key) AS active_households
FROM argus.fact_transactions
GROUP BY week_no
ORDER BY week_no
"""

with engine.connect() as conn:
    weekly = pd.read_sql(text(query), conn)

engine.dispose()

weekly["week_no"] = weekly["week_no"].astype(int)

weekly["weekly_revenue"] = pd.to_numeric(
    weekly["weekly_revenue"],
    errors="coerce"
)

if weekly["weekly_revenue"].isna().any():
    raise ValueError("Weekly revenue contains missing values.")

if weekly.empty:
    raise ValueError("No weekly revenue data was returned.")

all_weeks = np.arange(
    weekly["week_no"].min(),
    weekly["week_no"].max() + 1
)

weekly = (
    weekly.set_index("week_no")
    .reindex(all_weeks)
    .rename_axis("week_no")
)

weekly[["weekly_revenue", "baskets", "active_households"]] = (
    weekly[["weekly_revenue", "baskets", "active_households"]]
    .fillna(0)
)

weekly = weekly.reset_index()

series = weekly.set_index("week_no")["weekly_revenue"]

if len(series) < MIN_TRAIN_WEEKS + TEST_WEEKS:
    raise ValueError(
        "Not enough observations for the forecasting experiment."
    )

print(
    f"Loaded {len(series)} weeks of revenue "
    f"from week {series.index.min()} "
    f"through week {series.index.max()}."
)


"""
15.3 Define the candidate forecasting models.

I included two simple forecasting benchmarks and two statistical
time-series models.

The naive method repeats the most recent observation, while the
moving-average method uses the previous four weeks.

Exponential smoothing estimates the underlying level and trend.
SARIMA captures autoregressive and moving-average relationships
without imposing an unsupported seasonal cycle.
"""

def forecast_naive(history, horizon):
    return np.repeat(
        float(history.iloc[-1]),
        horizon
    )


def forecast_moving_average(history, horizon):
    window = min(4, len(history))

    return np.repeat(
        float(history.iloc[-window:].mean()),
        horizon
    )


def forecast_ets(history, horizon):
    model = ExponentialSmoothing(
        history.to_numpy(dtype=float),
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated"
    )

    fitted = model.fit(optimized=True)

    return np.asarray(
        fitted.forecast(horizon),
        dtype=float
    )


def forecast_sarima(history, horizon):
    model = SARIMAX(
        history.to_numpy(dtype=float),
        order=(1, 1, 1),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False)

    return np.asarray(
        fitted.forecast(steps=horizon),
        dtype=float
    )


models = {
    "Naive": forecast_naive,
    "Moving Average": forecast_moving_average,
    "Exponential Smoothing": forecast_ets,
    "SARIMA": forecast_sarima
}


"""
15.4 — Define forecasting evaluation metrics.

I evaluated prediction errors using MAE, RMSE, WAPE, and bias.

MAE measures the average absolute error in dollars, while RMSE
places greater emphasis on unusually large errors.

WAPE expresses total absolute error relative to observed revenue.
Bias indicates whether forecasts systematically overestimate or
underestimate actual revenue.
"""

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.sum(np.abs(actual))

    wape = (
        100 * np.sum(np.abs(errors)) / denominator
        if denominator > 0 else np.nan
    )

    bias = np.mean(errors)

    return {
        "mae": mae,
        "rmse": rmse,
        "wape_pct": wape,
        "bias": bias
    }


"""
15.5 — Reserve the final eight weeks for testing.

I separated the most recent eight weeks before comparing the
forecasting models.

Only the earlier historical observations are available during
backtesting and model selection.
"""

development = series.iloc[:-TEST_WEEKS]
test = series.iloc[-TEST_WEEKS:]

if len(development) < MIN_TRAIN_WEEKS + FORECAST_HORIZON:
    raise ValueError(
        "Insufficient development history for rolling backtesting."
    )


"""
15.6 — Perform expanding-window backtesting.

I simulated historical forecasting decisions by repeatedly training
each model on past observations and predicting the next eight weeks.

The training window expands as the forecast origin moves forward,
and the final holdout period remains completely excluded.

All models are evaluated on identical forecast origins to ensure
a consistent comparison.
"""

backtest_rows = []
backtest_predictions = []

origins = list(range(
    MIN_TRAIN_WEEKS,
    len(development) - FORECAST_HORIZON + 1,
    BACKTEST_STEP
))

if not origins:
    raise ValueError("No valid backtesting origins were generated.")

for origin in origins:

    history = development.iloc[:origin]

    actual = development.iloc[
        origin:origin + FORECAST_HORIZON
    ]

    for name, forecast_function in models.items():

        try:
            predicted = forecast_function(
                history,
                FORECAST_HORIZON
            )

            if not np.all(np.isfinite(predicted)):
                raise ValueError("Non-finite forecast values.")

            metrics = calculate_metrics(
                actual.values,
                predicted
            )

            backtest_rows.append({
                "model": name,
                "origin_week": int(history.index[-1]),
                **metrics
            })

            for week, observed, estimate in zip(
                actual.index,
                actual.values,
                predicted
            ):
                backtest_predictions.append({
                    "model": name,
                    "origin_week": int(history.index[-1]),
                    "target_week": int(week),
                    "actual": float(observed),
                    "predicted": float(estimate),
                    "error": float(estimate - observed)
                })

        except Exception as exc:
            raise RuntimeError(
                f"{name} failed at forecast origin "
                f"{history.index[-1]}: {exc}"
            ) from exc

backtest = pd.DataFrame(backtest_rows)

backtest_detail = pd.DataFrame(backtest_predictions)

backtest_summary = (
    backtest.groupby("model", as_index=False)
    .agg(
        backtest_origins=("origin_week", "nunique"),
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        wape_pct=("wape_pct", "mean"),
        bias=("bias", "mean")
    )
    .sort_values("mae")
)

best_name = backtest_summary.iloc[0]["model"]

print(f"\nSelected forecasting model: {best_name}")


"""
15.7 — Evaluate the selected model on the final holdout.

I fitted the backtesting-selected model to the development period
and generated predictions for the eight previously unseen weeks.

The resulting errors provide a final evaluation of forecasting
performance without using the test period for model selection.
"""

best_function = models[best_name]

test_forecast = best_function(
    development,
    TEST_WEEKS
)

test_metrics = calculate_metrics(
    test.values,
    test_forecast
)

test_results = pd.DataFrame({
    "week_no": test.index,
    "actual_revenue": test.values,
    "forecast_revenue": test_forecast
})

test_results["error"] = (
    test_results["forecast_revenue"]
    - test_results["actual_revenue"]
)

test_results["absolute_error"] = (
    test_results["error"].abs()
)


"""
15.8 — Estimate forecast uncertainty from backtest residuals.

I constructed approximate 95% prediction intervals using the
distribution of historical out-of-sample forecast errors.

Residuals were grouped by forecast horizon to reflect how
uncertainty can change across the eight-week forecast.

These empirical intervals are descriptive estimates rather than
guaranteed coverage intervals, particularly with a limited number
of historical backtesting origins.
"""

selected_backtest = backtest_detail[
    backtest_detail["model"] == best_name
].copy()

selected_backtest["horizon"] = (
    selected_backtest["target_week"]
    - selected_backtest["origin_week"]
)

intervals = (
    selected_backtest.groupby("horizon")["error"]
    .agg(
        lower_error=lambda x: np.quantile(x, 0.025),
        upper_error=lambda x: np.quantile(x, 0.975)
    )
    .reset_index()
)


"""
15.9 — Generate the next eight weeks of revenue forecasts.

I refitted the selected forecasting method using all available
historical observations.

The forward forecast covers eight relative weeks beyond the
final observed week, with uncertainty bounds derived from
historical out-of-sample forecast errors.
"""

future_predictions = best_function(
    series,
    FORECAST_HORIZON
)

future_weeks = np.arange(
    int(series.index.max()) + 1,
    int(series.index.max()) + FORECAST_HORIZON + 1
)

future = pd.DataFrame({
    "week_no": future_weeks,
    "horizon": np.arange(1, FORECAST_HORIZON + 1),
    "forecast_revenue": future_predictions
})

future = future.merge(
    intervals,
    on="horizon",
    how="left"
)

future["lower_95"] = (
    future["forecast_revenue"] - future["upper_error"]
)

future["upper_95"] = (
    future["forecast_revenue"] - future["lower_error"]
)

future["lower_95"] = future["lower_95"].clip(lower=0)

future["forecast_revenue"] = (
    future["forecast_revenue"].clip(lower=0)
)

future["upper_95"] = future["upper_95"].clip(lower=0)


"""
15.10 — Save the forecasting results.

I consolidated the historical series, backtesting comparison,
final holdout predictions, future forecasts, and uncertainty
estimates into one Excel workbook.

The workbook provides the supporting data needed for Tableau
visualizations and the final ARGUS portfolio notebook.
"""

with pd.ExcelWriter(
    output_dir / "15_forecasting_results.xlsx",
    engine="openpyxl"
) as writer:

    weekly.to_excel(
        writer,
        sheet_name="Historical Revenue",
        index=False
    )

    backtest_summary.to_excel(
        writer,
        sheet_name="Model Comparison",
        index=False
    )

    test_results.to_excel(
        writer,
        sheet_name="Final Test",
        index=False
    )

    future.to_excel(
        writer,
        sheet_name="Future Forecast",
        index=False
    )

    intervals.to_excel(
        writer,
        sheet_name="Forecast Intervals",
        index=False
    )


"""
15.11 — Visualize historical revenue and forecast accuracy.

I created a holdout comparison chart to examine how closely the
selected model predicted the final eight observed weeks.

A second chart combines historical weekly revenue, the forward
eight-week forecast, and approximate prediction intervals.
"""

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    development.index[-20:],
    development.values[-20:],
    label="Training history"
)

ax.plot(
    test.index,
    test.values,
    marker="o",
    label="Actual test revenue"
)

ax.plot(
    test.index,
    test_forecast,
    marker="o",
    linestyle="--",
    label=f"{best_name} forecast"
)

ax.set_title("ARGUS — Final Eight-Week Forecast Evaluation")
ax.set_xlabel("Relative Week")
ax.set_ylabel("Weekly Revenue ($)")
ax.legend()

plt.tight_layout()
plt.savefig(
    output_dir / "15_forecast_test.png",
    dpi=200
)
plt.close()


fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    series.index,
    series.values,
    label="Historical revenue"
)

ax.plot(
    future["week_no"],
    future["forecast_revenue"],
    marker="o",
    label="Future forecast"
)

ax.fill_between(
    future["week_no"].to_numpy(),
    future["lower_95"].to_numpy(),
    future["upper_95"].to_numpy(),
    alpha=0.20,
    label="Approximate 95% interval"
)

ax.set_title("ARGUS — Eight-Week Revenue Forecast")
ax.set_xlabel("Relative Week")
ax.set_ylabel("Weekly Revenue ($)")
ax.legend()

plt.tight_layout()
plt.savefig(
    output_dir / "15_future_forecast.png",
    dpi=200
)
plt.close()


"""
15.12 — Generate the consolidated forecasting report.

I summarized the historical data, rolling backtesting results,
final test accuracy, and eight-week forward revenue forecast.

The report also documents uncertainty and limitations relevant
to operational forecasting and business planning.
"""

future_total = future["forecast_revenue"].sum()

report = [
    "ARGUS — PHASE 15 TIME-SERIES FORECASTING REPORT",
    "",
    "BUSINESS OBJECTIVE",
    "Forecast weekly retail revenue for the next eight weeks.",
    "",
    "HISTORICAL DATA",
    f"Observed weeks: {len(series)}",
    f"First relative week: {series.index.min()}",
    f"Last relative week: {series.index.max()}",
    f"Historical total revenue: ${series.sum():,.2f}",
    f"Average weekly revenue: ${series.mean():,.2f}",
    "",
    "BACKTEST MODEL COMPARISON",
    backtest_summary.round(2).to_string(index=False),
    "",
    f"SELECTED MODEL: {best_name}",
    "",
    "FINAL EIGHT-WEEK TEST PERFORMANCE",
    f"MAE: ${test_metrics['mae']:,.2f}",
    f"RMSE: ${test_metrics['rmse']:,.2f}",
    f"WAPE: {test_metrics['wape_pct']:.2f}%",
    f"Forecast bias: ${test_metrics['bias']:,.2f}",
    "",
    "FUTURE EIGHT-WEEK FORECAST",
    future[
        ["week_no", "forecast_revenue", "lower_95", "upper_95"]
    ].round(2).to_string(index=False),
    "",
    f"Total projected revenue: ${future_total:,.2f}",
    "",
    "LIMITATIONS",
    "- Forecasts use relative weeks rather than calendar dates.",
    "- The dataset contains a limited historical time series.",
    "- No external economic or promotional predictors were used.",
    "- Future revenue estimates assume broadly similar conditions.",
    "- Prediction intervals are approximate and not coverage-calibrated.",
    "- Forecasting accuracy may deteriorate during structural changes."
]

report_text = "\n".join(report)

(output_dir / "15_forecasting_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)
print(f"\nFiles saved to: {output_dir.resolve()}")
