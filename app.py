from __future__ import annotations

from pathlib import Path

import streamlit as st

from models.prophet_model import fit_and_forecast
from utils import plotting, preprocessing


DATA_PATH = Path("data") / "Sample - Superstore.xls"


@st.cache_data(show_spinner=False)
def load_sample_data():
    return preprocessing.load_and_preprocess(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_uploaded_data(file):
    return preprocessing.load_and_preprocess(file)


def render_dataset_overview(df):
    stats = preprocessing.describe_dataset(df)
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{stats['rows']:,}")
    col2.metric("Date Range", f"{stats['start_date'].date()} → {stats['end_date'].date()}")
    col3.metric("Total Sales", f"${stats['total_sales']:,.0f}")
    col4.metric("Avg. Daily Sales", f"${stats['avg_daily_sales']:,.0f}")
    st.caption("Data aggregated at the daily level for Prophet (ds, y).")
    st.dataframe(df.head(10))


def render_interpretation_section():
    st.subheader("How to Interpret the Forecast")
    st.markdown(
        """
        - **Trend behavior:** The trend line captures long-term growth or decline. A rising trend means baseline demand is increasing even before seasonality.
        - **Weekly vs. yearly seasonality:** Weekly seasonality shows systematic day-of-week effects (e.g., weekends vs weekdays). Yearly seasonality surfaces holiday or month-driven swings. If a toggle is off, that effect is excluded from the model.
        - **Uncertainty intervals:** The shaded band reflects plausible ranges (80% interval). Wider bands = lower confidence; narrow bands = more certainty in predicted demand.
        - **Changepoint sensitivity:** Higher changepoint prior scale lets the model react faster to sudden shifts but risks overfitting noise. Lower values enforce smoother trends but may miss rapid changes.
        """
    )


def main():
    st.set_page_config(
        page_title="Demand Forecasting Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Demand Forecasting Dashboard")
    st.caption("Retail demand forecasting with Facebook Prophet and Plotly")

    with st.sidebar:
        st.header("Model Controls")
        forecast_days = st.radio("Forecast horizon (days)", [30, 60, 90], index=2)
        changepoint_prior_scale = st.slider(
            "Changepoint prior scale", min_value=0.001, max_value=0.5, value=0.05, step=0.01
        )
        seasonality_prior_scale = st.slider(
            "Seasonality prior scale", min_value=0.1, max_value=20.0, value=10.0, step=0.1
        )
        weekly_seasonality = st.checkbox("Enable weekly seasonality", value=True)
        yearly_seasonality = st.checkbox("Enable yearly seasonality", value=True)
        st.markdown("---")
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel (optional)", type=["csv", "xls", "xlsx"], accept_multiple_files=False
        )
        st.caption("If no file is uploaded, the bundled sample data is used.")

    try:
        if uploaded_file:
            data = load_uploaded_data(uploaded_file)
        else:
            data = load_sample_data()
    except Exception as exc:  # pragma: no cover - defensive UI
        st.error(f"Could not load data: {exc}")
        st.stop()

    render_dataset_overview(data)

    if data.empty:
        st.error("Dataset is empty after preprocessing.")
        st.stop()

    st.markdown("---")
    st.subheader("Forecast")
    with st.spinner("Training Prophet model and generating forecast..."):
        model, forecast = fit_and_forecast(
            data,
            forecast_days=forecast_days,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_prior_scale=seasonality_prior_scale,
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
        )

    forecast_fig = plotting.plot_history_and_forecast(data, forecast)
    st.plotly_chart(forecast_fig, use_container_width=True)

    trend_fig = plotting.plot_trend(forecast)
    weekly_fig = plotting.plot_weekly_component(model) if weekly_seasonality else None
    yearly_fig = plotting.plot_yearly_component(model) if yearly_seasonality else None

    st.subheader("Trend & Seasonality Analysis")
    st.plotly_chart(
        plotting.plot_components_grid(forecast, trend_fig, weekly_fig, yearly_fig),
        use_container_width=True,
    )

    if weekly_fig:
        st.plotly_chart(weekly_fig, use_container_width=True)
    else:
        st.info("Weekly seasonality disabled.")

    if yearly_fig:
        st.plotly_chart(yearly_fig, use_container_width=True)
    else:
        st.info("Yearly seasonality disabled.")

    render_interpretation_section()

    st.markdown("---")
    st.subheader("Limitations & Notes")
    st.markdown(
        """
        - The default forecast horizon is capped at 90 days to avoid overextending uncertainty.
        - Historical promotions, stockouts, or pricing effects are not modeled explicitly.
        - Uploaded datasets must include `Order Date` and `Sales` columns or Prophet-ready `ds`, `y`.
        """
    )


if __name__ == "__main__":
    main()

