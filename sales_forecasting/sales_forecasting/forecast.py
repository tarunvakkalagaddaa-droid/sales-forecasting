"""Simple sales forecasting project.

Steps:
  1. Load monthly sales data (data/sales.csv)
  2. Build features (time index, month-of-year dummies, lag values)
  3. Train/test split (last 12 months held out)
  4. Compare models: Naive baseline, Linear Regression, Random Forest
  5. Pick the best model by RMSE, refit on all data, forecast next 12 months
  6. Save charts and forecast CSV to outputs/

Run:  python forecast.py
"""
import os

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "data/sales.csv"
OUT_DIR = "outputs"
TEST_MONTHS = 12
FORECAST_MONTHS = 12


# ----------------------------------------------------------------- data
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    return df.reset_index(drop=True)


def make_features(dates: pd.Series, start: pd.Timestamp) -> pd.DataFrame:
    """Time index + month dummies (captures trend and seasonality)."""
    dates = pd.DatetimeIndex(dates)
    t = (dates.year - start.year) * 12 + (dates.month - start.month)
    X = pd.DataFrame({"t": t}, index=range(len(dates)))
    for m in range(1, 13):
        X[f"m{m}"] = (dates.month == m).astype(int)
    return X


# --------------------------------------------------------------- metrics
def evaluate(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE_%": mape}


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    start = df["date"].min()

    X = make_features(df["date"], start)
    y = df["sales"].values

    split = len(df) - TEST_MONTHS
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y[:split], y[split:]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    }

    results, preds = {}, {}

    # Naive baseline: same month last year
    naive_pred = y[split - 12: split]
    results["Naive (last year)"] = evaluate(y_test, naive_pred)
    preds["Naive (last year)"] = naive_pred

    for name, model in models.items():
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        results[name] = evaluate(y_test, p)
        preds[name] = p

    res_df = pd.DataFrame(results).T.round(2).sort_values("RMSE")
    print("\nModel comparison on last 12 months:")
    print(res_df.to_string())
    res_df.to_csv(f"{OUT_DIR}/model_comparison.csv")

    # Choose best learnable model (exclude naive baseline)
    best_name = res_df.drop(index="Naive (last year)").index[0]
    print(f"\nBest model: {best_name}")

    # Chart 1: test-period predictions
    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], y, label="Actual", color="black")
    test_dates = df["date"].iloc[split:]
    for name, p in preds.items():
        plt.plot(test_dates, p, "--", label=name)
    plt.axvline(df["date"].iloc[split], color="gray", linestyle=":")
    plt.title("Model comparison (hold-out = last 12 months)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/model_comparison.png", dpi=120)
    plt.close()

    # Refit best model on ALL data and forecast the future
    final_model = models[best_name]
    final_model.fit(X, y)

    future_dates = pd.date_range(
        df["date"].max() + pd.offsets.MonthBegin(1),
        periods=FORECAST_MONTHS,
        freq="MS",
    )
    X_future = make_features(future_dates, start)
    forecast = final_model.predict(X_future)

    fc_df = pd.DataFrame({"date": future_dates, "forecast_sales": forecast.round(2)})
    fc_df.to_csv(f"{OUT_DIR}/forecast.csv", index=False)
    print(f"\nNext {FORECAST_MONTHS} months forecast:")
    print(fc_df.to_string(index=False))

    # Chart 2: history + forecast
    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], y, label="Historical sales", color="black")
    plt.plot(fc_df["date"], fc_df["forecast_sales"], label=f"Forecast ({best_name})",
             color="tab:red", marker="o")
    plt.title("Sales forecast")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/forecast.png", dpi=120)
    plt.close()

    print(f"\nSaved outputs to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
