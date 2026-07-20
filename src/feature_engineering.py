"""
feature_engineering.py
------------------------
Combines:
    - raw OHLCV prices
    - technical indicators
    - daily aggregated news sentiment
into one model-ready DataFrame, and creates the prediction target
(next day's closing price).

Run directly:
    python src/feature_engineering.py
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import config
from technical_indicators import add_all_indicators


def build_feature_dataset(ticker: str = config.TICKER) -> pd.DataFrame:
    price_path = config.DATA_RAW_DIR / f"{ticker}_ohlcv.csv"
    if not price_path.exists():
        raise FileNotFoundError(f"{price_path} not found. Run data_loader.py first.")
    prices = pd.read_csv(price_path, parse_dates=["date"])

    # --- Technical indicators -------------------------------------------------
    df = add_all_indicators(prices)

    # --- News sentiment (left-join; missing days = neutral / no news) --------
    sentiment_path = config.DATA_PROCESSED_DIR / f"{ticker}_daily_sentiment.csv"
    if sentiment_path.exists():
        sentiment = pd.read_csv(sentiment_path, parse_dates=["date"])
        sentiment = sentiment.drop(columns=["ticker"], errors="ignore")
        df = df.merge(sentiment, on="date", how="left")
    else:
        print("[feature_engineering] No sentiment file found — filling neutral sentiment.")
        df["headline_count"] = 0
        df["avg_sentiment"] = 0.0
        df["positive_count"] = 0
        df["negative_count"] = 0
        df["neutral_count"] = 0

    # Days with no news -> treat as neutral / zero activity, not missing.
    news_cols = ["headline_count", "avg_sentiment", "positive_count",
                 "negative_count", "neutral_count"]
    df[news_cols] = df[news_cols].fillna(0)

    # Rolling sentiment trend (3-day / 7-day average) smooths daily noise
    df["Sentiment_MA_3"] = df["avg_sentiment"].rolling(window=3, min_periods=1).mean()
    df["Sentiment_MA_7"] = df["avg_sentiment"].rolling(window=7, min_periods=1).mean()

    # --- Target: next day's closing price -------------------------------------
    df[config.TARGET_COL] = df["close"].shift(-1)

    # Drop rows where indicators are NaN (initial warm-up window) or target is NaN
    df = df.dropna().reset_index(drop=True)

    return df


def main():
    df = build_feature_dataset()
    out_path = config.DATA_PROCESSED_DIR / f"{config.TICKER}_features.csv"
    df.to_csv(out_path, index=False)
    print(f"[feature_engineering] Built feature dataset: {df.shape[0]} rows, "
          f"{df.shape[1]} columns -> {out_path}")


if __name__ == "__main__":
    main()
