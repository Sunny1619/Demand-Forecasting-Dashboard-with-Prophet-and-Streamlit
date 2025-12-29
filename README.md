# Demand Forecasting Dashboard (Streamlit + Prophet)

Production-ready Streamlit app for retail demand forecasting using Facebook Prophet, Plotly, and a daily-aggregated Superstore sales dataset from kaggle (∼10k rows, 2014–2017).

## Project Structure
```
project/
├── app.py                   # Streamlit entry point
├── data/
│   └── Sample - Superstore.xls  # Raw Superstore data (used by default)
├── models/
│   └── prophet_model.py     # Prophet model creation & forecasting
├── utils/
│   ├── preprocessing.py     # Data cleaning & aggregation helpers
│   └── plotting.py          # Plotly visualizations
├── requirements.txt
└── README.md
```

## Dataset
- Source: Superstore retail transactions (approx. 9,994 rows) located at `data/Sample - Superstore.xls`.
- Date range: 2014-01-03 to 2017-12-30.
- In-app preprocessing: Aggregates to daily sales, renames to Prophet format (`ds`, `y`), and fills missing dates with 0 to ensure a continuous daily index.
- Uploads: You can upload another CSV/Excel with `Order Date` and `Sales` columns (or already-prepared `ds`, `y`).

## Tech Stack
- Python 3.10+
- Streamlit
- Facebook Prophet
- Pandas
- Plotly

## Setup
```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Run the Dashboard
```bash
python -m streamlit run app.py
```
Open the provided local URL in your browser.

## Screenshots
![Dashboard Overview](screenshots/1.png)
![Model Controls & Forecast](screenshots/2.png)
![Trend & Seasonality Components](screenshots/3.png)
![Interpretation Guide](screenshots/4.png)

## How Prophet Works (High Level)
Prophet is an additive time-series model:
- **Trend:** Piecewise linear or logistic growth with changepoints where the slope can shift.
- **Seasonality:** Fourier-based periodic terms (weekly/yearly here) capturing recurring patterns.
- **Holidays/events:** Not used in this demo, but supported.
- **Uncertainty:** Bayesian posterior predictive intervals reflect plausible ranges around the forecast.

## Dashboard Features
- Daily aggregation of historical sales (ds, y) with missing dates filled.
- Sidebar controls:
  - Forecast horizon: 30 / 60 / 90 days (default 90).
  - Changepoint prior scale and seasonality prior scale sliders.
  - Toggles for weekly and yearly seasonality.
- Visuals (Plotly):
  - Historical vs. forecast with uncertainty bands.
  - Trend component.
  - Weekly and yearly seasonality shapes.
- Interpretation guide in plain language for non-ML users.
- File uploader for custom datasets with defensive validation.

## Interpreting Results
- **Trend:** Long-term direction of baseline demand. Rising trend = growing base demand independent of weekly/yearly effects.
- **Weekly seasonality:** Systematic day-of-week effects (weekday vs weekend patterns).
- **Yearly seasonality:** Month/holiday-driven swings across the year.
- **Uncertainty intervals:** Shaded bands (80% default) show plausible ranges; wider bands imply lower confidence.
- **Changepoint sensitivity:** Higher changepoint prior scale reacts faster to abrupt shifts (risk overfitting); lower values smooth the trend (risk underreacting).

## Limitations
- No explicit handling of promotions, price changes, or stockouts.
- Forecast horizon capped to 90 days to avoid overconfident long-range extrapolation.
- Prophet assumes additivity; multiplicative effects are not configured here.
- Outliers are not auto-removed; consider pre-cleaning if heavy anomalies exist.

## Future Improvements
- Add holiday/event calendars for promotions and regional holidays.
- Automatic anomaly detection/outlier capping before training.
- Model comparison (Prophet vs. ARIMA/AutoETS vs. Gradient Boosting) with backtests.
- Persisted experiment tracking and MLflow logging.

