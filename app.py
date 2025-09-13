import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.express as px

st.title("📊 Business Sales Forecasting Dashboard")

# Upload CSV
uploaded_file = st.file_uploader("Upload your sales CSV file", type=["csv"])

if uploaded_file is not None:
    # Load data
    data = pd.read_csv(uploaded_file)

    # Check if correct columns exist
    if "Date" not in data.columns or "Sales" not in data.columns:
        st.error("CSV must have 'Date' and 'Sales' columns!")
    else:
        # Prepare data
        data["Date"] = pd.to_datetime(data["Date"])
        df = data.rename(columns={"Date": "ds", "Sales": "y"})

        # Show raw data
        st.subheader("📄 Raw Data Preview")
        st.write(data.head())

        # Plot sales trend
        st.subheader("📈 Sales Over Time")
        fig = px.line(data, x="Date", y="Sales", title="Sales Trend")
        st.plotly_chart(fig)

        # Prophet Model
        model = Prophet()
        model.fit(df)

        # Forecast future
        future = model.make_future_dataframe(periods=10)
        forecast = model.predict(future)

        # Show forecast table
        st.subheader("🔮 Forecasted Sales (Next 10 Days)")
        st.write(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10))

        # Plot forecast
        st.subheader("📊 Forecast Graph")
        fig2 = px.line(forecast, x="ds", y="yhat", title="Forecasted Sales")
        fig2.add_scatter(x=data["Date"], y=data["Sales"], mode="markers", name="Actual Sales")
        st.plotly_chart(fig2)
else:
    st.info("👆 Please upload a CSV file with 'Date' and 'Sales' columns to begin.")
