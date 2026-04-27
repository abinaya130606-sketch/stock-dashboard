import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Stock Dashboard", layout="wide")

st.title("📈 Smart Stock Dashboard")

stocks = [
"AAPL","MSFT","GOOGL","AMZN","TSLA","META","NVDA","NFLX","INTC","AMD",
"TCS.NS","INFY.NS","RELIANCE.NS","HDFCBANK.NS"
]

symbol = st.selectbox("Select Company", stocks)

# 🔄 Load data safely
data = yf.download(symbol, period="3mo")

if data.empty:
    st.error("❌ Data not available. Try another stock.")
    st.stop()

# 📊 Candlestick Chart
st.subheader("📈 Candlestick Chart")

fig = go.Figure(data=[go.Candlestick(
    x=data.index,
    open=data['Open'],
    high=data['High'],
    low=data['Low'],
    close=data['Close']
)])

st.plotly_chart(fig, use_container_width=True)

# 🤖 Prediction
st.subheader("🤖 Next Day Prediction")

data["Price_Change"] = data["Close"].shift(-1) - data["Close"]
data["Direction"] = np.where(data["Price_Change"] > 0,1,0)

data = data.dropna()

if len(data) < 10:
    st.warning("⚠️ Not enough data for prediction")
else:
    X = data[["Open","High","Low","Close","Volume"]]
    y = data["Direction"]

    model = RandomForestClassifier()
    model.fit(X,y)

    pred = model.predict(X.tail(1))

    if pred[0]==1:
        st.success("📈 Stock May Go UP Tomorrow")
    else:
        st.error("📉 Stock May Go DOWN Tomorrow")

st.markdown("---")
st.caption("📊 Stock Prediction Mini Project")
