"""
app.py
--------
Streamlit dashboard for the AI-Powered Stock News Sentiment &
Stock Price Forecasting project.

Run with:
    streamlit run src/app.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
import config
from predict import predict_next_close

st.set_page_config(
    page_title="AI Stock Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def load_features(ticker: str) -> pd.DataFrame:
    path = config.DATA_PROCESSED_DIR / f"{ticker}_features.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(ttl=3600)
def load_raw_prices(ticker: str) -> pd.DataFrame:
    path = config.DATA_RAW_DIR / f"{ticker}_ohlcv.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(ttl=3600)
def load_model_comparison(ticker: str) -> pd.DataFrame:
    path = config.REPORTS_DIR / f"{ticker}_model_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


@st.cache_data(ttl=3600)
def load_test_predictions(ticker: str) -> pd.DataFrame:
    path = config.PREDICTIONS_DIR / f"{ticker}_test_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


def models_available(ticker: str) -> bool:
    return all(Path(p).exists() for p in [
        config.MODEL_FILENAMES["linear_regression"],
        config.MODEL_FILENAMES["random_forest"],
        config.MODEL_FILENAMES["xgboost"],
        config.MODEL_FILENAMES["scaler"],
        config.MODEL_FILENAMES["feature_list"],
    ])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Settings")
ticker = st.sidebar.text_input("Ticker", value=config.TICKER).upper().strip()
st.sidebar.caption(
    "This dashboard reads pre-generated data/model files. "
    "Run the pipeline (`data_loader.py` → `news_fetcher.py` → "
    "`sentiment_analysis.py` → `feature_engineering.py` → `train_model.py`) "
    "for a new ticker before selecting it here."
)

page = st.sidebar.radio(
    "Navigate",
    ["📈 Price Overview", "🔮 Prediction", "📰 News Sentiment", "🧠 Model Performance"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**AI-Powered Stock News Sentiment & Price Forecasting**\n\n"
    "Built with yfinance, NewsAPI, VADER/FinBERT, scikit-learn, "
    "XGBoost, and Streamlit."
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("📈 AI-Powered Stock News Sentiment & Price Forecasting")
st.caption(
    f"Ticker: **{ticker}** · Next-day closing price forecast using technical "
    f"indicators + financial news sentiment."
)

features_df = load_features(ticker)
prices_df = load_raw_prices(ticker)

if prices_df.empty:
    st.warning(
        f"No data found for **{ticker}**. Run the pipeline first:\n\n"
        "```\npython src/data_loader.py\npython src/news_fetcher.py\n"
        "python src/sentiment_analysis.py\npython src/feature_engineering.py\n"
        "python src/train_model.py\n```"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Page: Price Overview
# ---------------------------------------------------------------------------

if page == "📈 Price Overview":
    col1, col2, col3, col4 = st.columns(4)
    latest = prices_df.iloc[-1]
    prev = prices_df.iloc[-2] if len(prices_df) > 1 else latest
    change = latest["close"] - prev["close"]
    pct_change = (change / prev["close"]) * 100

    col1.metric("Latest Close", f"${latest['close']:.2f}", f"{change:+.2f} ({pct_change:+.2f}%)")
    col2.metric("Volume", f"{int(latest['volume']):,}")
    col3.metric("Day High", f"${latest['high']:.2f}")
    col4.metric("Day Low", f"${latest['low']:.2f}")

    st.subheader("Candlestick Chart")
    lookback = st.slider("Days to display", 30, min(len(prices_df), 750), 180)
    plot_df = prices_df.tail(lookback)

    fig = go.Figure(data=[go.Candlestick(
        x=plot_df["date"], open=plot_df["open"], high=plot_df["high"],
        low=plot_df["low"], close=plot_df["close"], name=ticker,
    )])

    if not features_df.empty:
        merged = plot_df.merge(features_df[["date", "SMA_20", "SMA_50"]], on="date", how="left")
        fig.add_trace(go.Scatter(x=merged["date"], y=merged["SMA_20"], name="SMA 20",
                                   line=dict(width=1.3)))
        fig.add_trace(go.Scatter(x=merged["date"], y=merged["SMA_50"], name="SMA 50",
                                   line=dict(width=1.3)))

    fig.update_layout(xaxis_rangeslider_visible=False, height=550,
                       margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if not features_df.empty:
        st.subheader("RSI & MACD")
        c1, c2 = st.columns(2)
        recent = features_df.tail(lookback)

        with c1:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=recent["date"], y=recent["RSI_14"], name="RSI (14)"))
            fig_rsi.add_hline(y=70, line_dash="dot", line_color="red")
            fig_rsi.add_hline(y=30, line_dash="dot", line_color="green")
            fig_rsi.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                                   title="RSI (14)")
            st.plotly_chart(fig_rsi, use_container_width=True)

        with c2:
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=recent["date"], y=recent["MACD"], name="MACD"))
            fig_macd.add_trace(go.Scatter(x=recent["date"], y=recent["MACD_Signal"], name="Signal"))
            fig_macd.add_bar(x=recent["date"], y=recent["MACD_Hist"], name="Histogram")
            fig_macd.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                                    title="MACD")
            st.plotly_chart(fig_macd, use_container_width=True)

# ---------------------------------------------------------------------------
# Page: Prediction
# ---------------------------------------------------------------------------

elif page == "🔮 Prediction":
    st.subheader("Next-Day Closing Price Prediction")

    if not models_available(ticker):
        st.warning("No trained models found. Run `python src/train_model.py` first.")
        st.stop()

    if st.button("Run Prediction", type="primary"):
        with st.spinner("Predicting..."):
            result = predict_next_close(ticker)
        st.session_state["last_prediction"] = result

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown(
            f"Last known close on **{result['last_known_date']}**: "
            f"**${result['last_known_close']:.2f}**"
        )
        st.markdown(f"Forecast for **{result['prediction_for_date']}**:")

        cols = st.columns(len(result["predictions"]))
        for col, (model_name, pred) in zip(cols, result["predictions"].items()):
            change = pred - result["last_known_close"]
            pct = change / result["last_known_close"] * 100
            col.metric(model_name.replace("_", " ").title(), f"${pred:.2f}", f"{change:+.2f} ({pct:+.2f}%)")

        avg_pred = sum(result["predictions"].values()) / len(result["predictions"])
        st.info(f"Ensemble average (mean of all 3 models): **${avg_pred:.2f}**")
    else:
        st.caption("Click **Run Prediction** to generate tomorrow's forecast.")

    st.markdown("---")
    st.subheader("Historical Test-Set Fit")
    test_preds = load_test_predictions(ticker)
    if not test_preds.empty:
        results = load_model_comparison(ticker)
        best_model = results["test_RMSE"].idxmin() if not results.empty else "xgboost"

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test_preds["date"], y=test_preds["actual_close"],
                                  name="Actual", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=test_preds["date"], y=test_preds[f"pred_{best_model}"],
                                  name=f"Predicted ({best_model})", line=dict(width=2, dash="dash")))
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10),
                           title=f"Held-out Test Period — Actual vs Predicted ({best_model})")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Run `train_model.py` to generate test-set predictions for this chart.")

# ---------------------------------------------------------------------------
# Page: News Sentiment
# ---------------------------------------------------------------------------

elif page == "📰 News Sentiment":
    st.subheader("Financial News Sentiment")

    sentiment_path = config.DATA_PROCESSED_DIR / f"{ticker}_daily_sentiment.csv"
    if not sentiment_path.exists():
        st.warning(
            "No sentiment data found. Run:\n\n"
            "```\npython src/news_fetcher.py\npython src/sentiment_analysis.py\n```"
        )
    else:
        sentiment_df = pd.read_csv(sentiment_path, parse_dates=["date"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Headlines", int(sentiment_df["headline_count"].sum()))
        c2.metric("Avg Sentiment", f"{sentiment_df['avg_sentiment'].mean():.3f}")
        latest_sent = sentiment_df.sort_values("date").iloc[-1]
        c3.metric("Latest Day Sentiment", f"{latest_sent['avg_sentiment']:.3f}",
                   help="Range roughly -1 (very negative) to +1 (very positive)")

        fig = go.Figure()
        fig.add_trace(go.Bar(x=sentiment_df["date"], y=sentiment_df["avg_sentiment"],
                              name="Avg Daily Sentiment",
                              marker_color=sentiment_df["avg_sentiment"].apply(
                                  lambda v: "seagreen" if v > 0.05 else ("indianred" if v < -0.05 else "gray"))))
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10),
                           title="Daily Average Sentiment Score")
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "NewsAPI's free tier only returns roughly the last 30 days of "
            "articles, so historical sentiment further back is not available "
            "unless you supply a paid/archival news source."
        )

        raw_news_path = config.DATA_NEWS_DIR / f"{ticker}_news_scored.csv"
        if raw_news_path.exists():
            st.subheader("Recent Headlines")
            news_df = pd.read_csv(raw_news_path).sort_values("date", ascending=False).head(25)
            st.dataframe(
                news_df[["date", "title", "source", "sentiment"]],
                use_container_width=True, hide_index=True,
            )

# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------

elif page == "🧠 Model Performance":
    st.subheader("Model Comparison (Held-Out Test Set)")

    results = load_model_comparison(ticker)
    if results.empty:
        st.warning("No trained models found. Run `python src/train_model.py` first.")
        st.stop()

    display_cols = ["test_MAE", "test_RMSE", "test_R2", "test_MAPE",
                     "cv_rmse_mean", "cv_rmse_std"]
    st.dataframe(results[display_cols].round(4), use_container_width=True)

    best_model = results["test_RMSE"].idxmin()
    st.success(f"🏆 Best model by test RMSE: **{best_model.replace('_', ' ').title()}**")

    fig = go.Figure()
    fig.add_bar(x=results.index, y=results["test_RMSE"], name="Test RMSE")
    fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10),
                       title="Test RMSE by Model (lower is better)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")
    model_choice = st.selectbox("Model", ["xgboost", "random_forest"])
    model_path = config.MODEL_FILENAMES.get(model_choice)
    feature_list_path = config.MODEL_FILENAMES["feature_list"]

    if model_path and Path(model_path).exists() and Path(feature_list_path).exists():
        model = joblib.load(model_path)
        feature_cols = joblib.load(feature_list_path)
        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=feature_cols)
            importances = importances.sort_values(ascending=True).tail(15)
            fig_imp = go.Figure(go.Bar(x=importances.values, y=importances.index, orientation="h"))
            fig_imp.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10),
                                   title=f"Top 15 Feature Importances — {model_choice}")
            st.plotly_chart(fig_imp, use_container_width=True)
    else:
        st.caption("Model file not found.")
