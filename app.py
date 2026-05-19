import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from utils.data_loader import load_data
from utils.indicators import add_indicators
from utils.model import train_models

# Page configuration
st.set_page_config(
    page_title="AI Stock Predictor",
    layout="wide"
)

# Sidebar
st.sidebar.title("Settings")

ticker = st.sidebar.text_input(
    "Stock Symbol",
    "AAPL"
)

selected_model = st.sidebar.selectbox(
    "Select ML Model",
    [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ]
)

# Main title
st.title("📈 AI Stock Market Prediction Dashboard")

st.write(
    "Machine Learning based stock price prediction system"
)

# Load stock data
data = load_data(ticker)

# Add technical indicators
data = add_indicators(data)

# Remove missing values
data.dropna(inplace=True)

# Train models
results, y_test = train_models(data)

# Top metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Rows of Data",
        len(data)
    )

with col2:
    st.metric(
        "Models Trained",
        len(results)
    )

with col3:
    latest_price = float(
        data['Close'].iloc[-1].item()
    )

    st.metric(
        "Latest Close Price",
        f"${latest_price:.2f}"
    )

# Stock data
st.subheader("Stock Data")

st.dataframe(data.tail())

# Download button
csv = data.to_csv().encode('utf-8')

st.download_button(
    "Download Stock Data CSV",
    csv,
    f"{ticker}_data.csv",
    "text/csv"
)

# Candlestick chart
st.subheader("Candlestick Chart")

fig_candle = go.Figure(
    data=[
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close']
        )
    ]
)

fig_candle.update_layout(
    xaxis_title="Date",
    yaxis_title="Price",
    height=600
)

st.plotly_chart(
    fig_candle,
    use_container_width=True
)

# Model comparison
st.subheader("Model Comparison")

for model_name, result in results.items():

    st.write(f"### {model_name}")

    st.write(f"RMSE: {result['rmse']:.2f}")

    st.write(f"MAE: {result['mae']:.2f}")

    st.write(f"R² Score: {result['r2']:.4f}")

# Prediction graph
st.subheader("Actual vs Predicted Prices")

result = results[selected_model]

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    y_test,
    label="Actual Prices"
)

ax.plot(
    result['predictions'],
    label="Predicted Prices"
)

ax.set_xlabel("Days")

ax.set_ylabel("Price")

ax.set_title(selected_model)

ax.legend()

st.pyplot(fig)

# Technical indicators
st.subheader("Technical Indicators")

fig2, ax2 = plt.subplots(figsize=(12, 6))

ax2.plot(
    data['Close'],
    label='Close Price'
)

ax2.plot(
    data['MA50'],
    label='50 Day MA'
)

ax2.plot(
    data['MA100'],
    label='100 Day MA'
)

ax2.set_xlabel("Date")

ax2.set_ylabel("Price")

ax2.legend()

st.pyplot(fig2)

# Future prediction
st.subheader("Next Day Prediction")

latest_features = data[
    [
        'Open',
        'High',
        'Low',
        'Volume',
        'MA50',
        'MA100'
    ]
].tail(1)

future_price = result['model'].predict(
    latest_features
)

predicted_value = float(future_price.flatten()[0])


st.success(
    f"{selected_model} Prediction: ${predicted_value:.2f}"
)