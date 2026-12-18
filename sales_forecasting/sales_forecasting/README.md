# Sales Forecasting (Simple Base Project)

Predicts future monthly sales from historical data using machine learning.

## Project structure

```
sales_forecasting/
├── generate_data.py   # creates sample data/sales.csv (skip if you have your own)
├── forecast.py        # main pipeline: features -> train -> compare -> forecast
├── requirements.txt
├── data/              # sales.csv goes here
└── outputs/           # charts + forecast CSV are saved here
```

## How it works

1. **Load data** - monthly sales with columns `date`, `sales`.
2. **Feature engineering** - a time index (trend) and month-of-year dummies (seasonality).
3. **Train/test split** - the last 12 months are held out for testing.
4. **Models compared** - Naive baseline (same month last year), Linear Regression, Random Forest.
5. **Metrics** - RMSE, MAE, MAPE.
6. **Forecast** - best model is retrained on all data and predicts the next 12 months.

## Setup & run

```bash
pip install -r requirements.txt
python generate_data.py     # optional: creates sample data
python forecast.py
```

## Using your own data

Replace `data/sales.csv` with a file in this format (monthly, first of month):

```
date,sales
2021-01-01,20500.00
2021-02-01,21200.50
...
```

## Outputs

- `outputs/model_comparison.csv` / `.png` - accuracy of each model
- `outputs/forecast.csv` - next 12 months predicted sales
- `outputs/forecast.png` - history + forecast chart

## Ideas to extend

- Add lag features, holidays, promotions, or price data
- Try Prophet, ARIMA/SARIMA or XGBoost
- Build a Streamlit dashboard for interactive forecasts
