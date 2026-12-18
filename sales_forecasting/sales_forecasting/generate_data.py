"""Generate a synthetic monthly sales dataset (trend + seasonality + noise).

Run:  python generate_data.py
Output: data/sales.csv
"""
import os

import numpy as np
import pandas as pd


def generate(n_months: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months)

    trend = 20000 + 350 * t                                  # steady growth
    seasonality = 4000 * np.sin(2 * np.pi * (dates.month - 1) / 12)  # yearly cycle
    festive_boost = np.where(dates.month.isin([10, 11, 12]), 3000, 0)  # Q4 bump
    noise = rng.normal(0, 1200, n_months)

    sales = trend + seasonality + festive_boost + noise
    return pd.DataFrame({"date": dates, "sales": sales.round(2)})


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/sales.csv", index=False)
    print(f"Saved data/sales.csv with {len(df)} rows")
