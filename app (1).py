import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly

st.title("Sales Forecasting Dashboard")

uploaded_file = st.file_uploader(
    "Upload Sales CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    # Convert date column
    df['Date'] = pd.to_datetime(df['Date'])

    # Group sales by date
    sales = df.groupby('Date')['Weekly_Sales'].sum().reset_index()

    # Rename columns
    sales.columns = ['ds', 'y']

    # Train model
    model = Prophet()

    model.fit(sales)

    # Future dates
    future = model.make_future_dataframe(periods=30)

    # Forecast
    forecast = model.predict(future)

    st.subheader("Forecast Data")

    st.write(
        forecast[['ds', 'yhat']].tail()
    )

    # Plot
    fig = plot_plotly(model, forecast)

    st.plotly_chart(fig)