import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Page setup
st.set_page_config(page_title="Stock Dashboard", layout="wide")

st.title("📈 Smart Stock Dashboard")

# Stock list
stocks = [
"AAPL","MSFT","GOOGL","AMZN","TSLA","META","NVDA","NFLX","INTC","AMD",
"TCS.NS","INFY.NS","RELIANCE.NS","HDFCBANK.NS"
]

symbol = st.selectbox("Select Company", stocks)

# ------------------ DATA FETCH ------------------
data = yf.download(symbol, period="3mo", interval="1d", progress=False)

data.reset_index(inplace=True)

if data.empty:
    st.error("❌ No data found. Try another stock.")
    st.stop()

# ------------------ MOVING AVERAGE ------------------
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()

# ------------------ CANDLESTICK ------------------
st.subheader("📊 Candlestick Chart")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=data['Date'],
    open=data['Open'],
    high=data['High'],
    low=data['Low'],
    close=data['Close'],
    name="Price"
))

# Moving average lines
fig.add_trace(go.Scatter(
    x=data['Date'],
    y=data["MA20"],
    line=dict(width=2),
    name="MA20"
))

fig.add_trace(go.Scatter(
    x=data['Date'],
    y=data["MA50"],
    line=dict(width=2),
    name="MA50"
))

st.plotly_chart(fig, use_container_width=True)

# ------------------ VOLUME ------------------
st.subheader("📊 Volume")

vol_fig = go.Figure()
vol_fig.add_bar(x=data['Date'], y=data["Volume"], name="Volume")

st.plotly_chart(vol_fig, use_container_width=True)

# ------------------ PREDICTION ------------------
st.subheader("🤖 Next Day Prediction")

data["Price_Change"] = data["Close"].shift(-1) - data["Close"]
data["Direction"] = np.where(data["Price_Change"] > 0,1,0)

data = data.dropna()

if len(data) < 20:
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

# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("📊 Stock Prediction Dashboard | Mini Project")
