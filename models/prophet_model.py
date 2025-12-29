from __future__ import annotations

import pandas as pd
from prophet import Prophet


def build_prophet_model(
    changepoint_prior_scale: float = 0.05,
    seasonality_prior_scale: float = 10.0,
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = True,
) -> Prophet:
    """
    Create a Prophet model with configurable priors and seasonalities.
    """
    return Prophet(
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_prior_scale=seasonality_prior_scale,
        weekly_seasonality=weekly_seasonality,
        yearly_seasonality=yearly_seasonality,
        daily_seasonality=False,
        interval_width=0.8,
    )


def fit_and_forecast(
    history: pd.DataFrame,
    forecast_days: int = 90,
    changepoint_prior_scale: float = 0.05,
    seasonality_prior_scale: float = 10.0,
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = True,
) -> tuple[Prophet, pd.DataFrame]:
    """
    Fit a Prophet model and generate a future forecast.

    Parameters
    ----------
    history:
        DataFrame with columns ``ds`` (datetime) and ``y`` (numeric).
    forecast_days:
        Horizon in days to predict into the future.
    """
    model = build_prophet_model(
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_prior_scale=seasonality_prior_scale,
        weekly_seasonality=weekly_seasonality,
        yearly_seasonality=yearly_seasonality,
    )
    model.fit(history)
    future = model.make_future_dataframe(periods=forecast_days, freq="D", include_history=True)
    forecast = model.predict(future)
    return model, forecast

