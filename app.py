import streamlit as st
import yfinance as yf
from prophet import Prophet
import pandas as pd
from datetime import datetime
import requests
from transformers import pipeline
import plotly.express as px

# Streamlit UI
st.set_page_config(page_title="Stock Market Dashboard", layout="wide")
st.title("📈 Real-Time Stock Market Sentiment & Forecasting Dashboard")

# ✅ Company Dropdown (Now with 7 companies)
company_dict = {
    "Apple (AAPL)": "AAPL",
    "Tesla (TSLA)": "TSLA",
    "Infosys (INFY)": "INFY",
    "Amazon (AMZN)": "AMZN",
    "Microsoft (MSFT)": "MSFT",
    "Google (GOOGL)": "GOOGL",
    "TCS (TCS.NS)": "TCS.NS"  
}

company_name = st.selectbox("Select Company", list(company_dict.keys()))
ticker_symbol = company_dict[company_name]

forecast_period = st.selectbox("Select Forecast Period (days):", [7, 30, 60])

# 📉 Fetch Stock Data
stock_data = yf.Ticker(ticker_symbol)
df = stock_data.history(period='1y').reset_index()
df = df[['Date', 'Close']]

# Display Historical Price
st.subheader(f"📉 Historical Stock Price for {ticker_symbol}")
fig = px.line(df, x='Date', y='Close', title='Past 1 Year Closing Price')
st.plotly_chart(fig)

# 📰 Fetch News Using News API
st.subheader("📰 Recent News Headlines")
news_api_key = "38e94f6352f04e73813f9e525284bf83"  # Replace with your NewsAPI key
news_url = f"https://newsapi.org/v2/everything?q={ticker_symbol}&sortBy=publishedAt&language=en&apiKey={news_api_key}"

try:
    news_response = requests.get(news_url)
    articles = news_response.json().get("articles", [])[:5]

    if articles:
        for i, article in enumerate(articles, start=1):
            title = article.get("title", "No title")
            link = article.get("url", "#")
            st.markdown(f"**{i}. [{title}]({link})**")
    else:
        st.info("No recent news found.")
except Exception as e:
    st.error(f"Error fetching news: {e}")

# 🧠 Sentiment Analysis on News
st.subheader("🧠 Sentiment Analysis of Latest News")

sentiment_model = pipeline("sentiment-analysis", model="ProsusAI/finbert")
try:
    sentiments = []
    for article in articles:
        title = article.get("title", "")
        if title:
            result = sentiment_model(title)[0]
            sentiments.append((title, result['label'], result['score']))

    for title, label, score in sentiments:
        st.write(f"📝 {title}")
        st.write(f"**Sentiment**: {label} | **Confidence**: {score:.2f}")
        st.markdown("---")
except Exception as e:
    st.error(f"Sentiment error: {e}")

# 🔮 Prophet Forecasting
st.subheader(f"🔮 Forecast Stock Price for Next {forecast_period} Days")

try:
    forecast_days = int(forecast_period)
    df_prophet = df[['Date', 'Close']].copy()
    df_prophet.rename(columns={'Date': 'ds', 'Close': 'y'}, inplace=True)

    # Remove timezone & NaN
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds']).dt.tz_localize(None)
    df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')
    df_prophet.dropna(inplace=True)

    model = Prophet()
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)

    fig_forecast = px.line(forecast, x='ds', y='yhat', title=f"{ticker_symbol.upper()} Forecast for {forecast_days} Days")
    st.plotly_chart(fig_forecast)

except Exception as e:
    st.error(f"❌ Forecasting Error: {e}")
