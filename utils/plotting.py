from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet


def plot_history_and_forecast(history: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    """
    Plot historical sales and future forecast with uncertainty intervals.
    """
    history_end = history["ds"].max()
    future_forecast = forecast[forecast["ds"] > history_end]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["ds"],
            y=history["y"],
            name="Actuals",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#1f77b4"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=future_forecast["ds"],
            y=future_forecast["yhat"],
            name="Forecast",
            mode="lines",
            line=dict(color="#ff7f0e"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pd.concat(
                [future_forecast["ds"], future_forecast["ds"][::-1]], ignore_index=True
            ),
            y=pd.concat(
                [future_forecast["yhat_upper"], future_forecast["yhat_lower"][::-1]],
                ignore_index=True,
            ),
            fill="toself",
            fillcolor="rgba(255, 127, 14, 0.15)",
            line=dict(color="rgba(255,127,14,0)"),
            hoverinfo="skip",
            name="Uncertainty",
            showlegend=True,
        )
    )

    fig.update_layout(
        title="Historical Sales vs. Forecast",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plot_trend(forecast: pd.DataFrame) -> go.Figure:
    """
    Plot the estimated trend component with credible intervals.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["trend"],
            name="Trend",
            mode="lines",
            line=dict(color="#2ca02c"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast["ds"], forecast["ds"][::-1]], ignore_index=True),
            y=pd.concat(
                [forecast["trend_upper"], forecast["trend_lower"][::-1]],
                ignore_index=True,
            ),
            fill="toself",
            fillcolor="rgba(44, 160, 44, 0.1)",
            line=dict(color="rgba(44,160,44,0)"),
            hoverinfo="skip",
            name="Trend Uncertainty",
            showlegend=True,
        )
    )
    fig.update_layout(
        title="Trend Component",
        xaxis_title="Date",
        yaxis_title="Trend Contribution",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plot_weekly_component(model: Prophet) -> go.Figure:
    """
    Plot weekly seasonality shape using model predictions over one full week.
    """
    future = model.make_future_dataframe(periods=7, freq="D", include_history=False)
    comp = model.predict(future)[["ds", "weekly"]].copy()
    comp["dow"] = comp["ds"].dt.day_name()
    comp["dow"] = pd.Categorical(
        comp["dow"],
        categories=[
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ],
        ordered=True,
    )
    comp = comp.sort_values("dow")

    fig = go.Figure(
        go.Scatter(
            x=comp["dow"],
            y=comp["weekly"],
            mode="lines+markers",
            line=dict(color="#d62728"),
            name="Weekly seasonality",
        )
    )
    fig.update_layout(
        title="Weekly Seasonality",
        xaxis_title="Day of Week",
        yaxis_title="Relative Effect on Sales",
        template="plotly_white",
    )
    return fig


def plot_yearly_component(model: Prophet) -> go.Figure:
    """
    Plot yearly seasonality shape over a single year.
    """
    future = model.make_future_dataframe(periods=365, freq="D", include_history=False)
    comp = model.predict(future)[["ds", "yearly"]].copy()
    comp["day"] = comp["ds"].dt.dayofyear

    fig = go.Figure(
        go.Scatter(
            x=comp["day"],
            y=comp["yearly"],
            mode="lines",
            line=dict(color="#9467bd"),
            name="Yearly seasonality",
        )
    )
    fig.update_layout(
        title="Yearly Seasonality",
        xaxis_title="Day of Year",
        yaxis_title="Relative Effect on Sales",
        template="plotly_white",
    )
    return fig


def plot_components_grid(
    forecast: pd.DataFrame,
    trend_fig: go.Figure,
    weekly_fig: go.Figure | None,
    yearly_fig: go.Figure | None,
) -> go.Figure:
    """
    Combine components into a 2x2 grid for compact display.
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Trend", "Weekly Seasonality", "Yearly Seasonality", ""),
    )

    for trace in trend_fig.data:
        fig.add_trace(trace, row=1, col=1)

    if weekly_fig:
        for trace in weekly_fig.data:
            fig.add_trace(trace, row=1, col=2)

    if yearly_fig:
        for trace in yearly_fig.data:
            fig.add_trace(trace, row=2, col=1)

    fig.update_layout(
        height=800,
        showlegend=False,
        template="plotly_white",
        title="Trend & Seasonality Components",
    )
    return fig

