"""
sentiment_analysis.py
------------------------
Scores news headlines/descriptions for sentiment and aggregates to a
daily sentiment score per ticker.

Two engines supported:
    - "vader"   : NLTK's VADER, fast, no downloads beyond the lexicon.
    - "finbert" : ProsusAI/finbert transformer, tuned for financial text,
                  heavier (downloads a model on first run).

Run directly:
    python src/sentiment_analysis.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config
from database import save_dataframe, init_db


def _get_vader_scorer():
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()


def _score_with_vader(texts: pd.Series) -> pd.Series:
    sia = _get_vader_scorer()
    return texts.fillna("").apply(lambda t: sia.polarity_scores(t)["compound"])


def _get_finbert_pipeline():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")


def _score_with_finbert(texts: pd.Series) -> pd.Series:
    clf = _get_finbert_pipeline()
    label_to_score = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    scores = []
    batch_size = 16
    texts_list = texts.fillna("").tolist()
    for i in range(0, len(texts_list), batch_size):
        batch = texts_list[i:i + batch_size]
        results = clf(batch, truncation=True)
        scores.extend([label_to_score[r["label"]] * r["score"] for r in results])
    return pd.Series(scores, index=texts.index)


def score_headlines(news_df: pd.DataFrame, engine: str = config.SENTIMENT_ENGINE) -> pd.DataFrame:
    """Adds a `sentiment` column (range roughly -1 to +1) to news_df."""
    if news_df.empty:
        news_df["sentiment"] = []
        return news_df

    text = (news_df["title"].fillna("") + ". " + news_df["description"].fillna(""))

    if engine == "finbert":
        print("[sentiment_analysis] Scoring with FinBERT (this may take a while)...")
        news_df["sentiment"] = _score_with_finbert(text)
    else:
        print("[sentiment_analysis] Scoring with VADER...")
        news_df["sentiment"] = _score_with_vader(text)

    return news_df


def aggregate_daily_sentiment(news_df: pd.DataFrame, ticker: str = config.TICKER) -> pd.DataFrame:
    """Aggregate per-article sentiment into one row per day."""
    if news_df.empty:
        return pd.DataFrame(columns=[
            "date", "ticker", "headline_count", "avg_sentiment",
            "positive_count", "negative_count", "neutral_count"
        ])

    def classify(s):
        if s > 0.05:
            return "positive"
        elif s < -0.05:
            return "negative"
        return "neutral"

    news_df["sentiment_class"] = news_df["sentiment"].apply(classify)

    grouped = news_df.groupby("date").agg(
        headline_count=("sentiment", "count"),
        avg_sentiment=("sentiment", "mean"),
    ).reset_index()

    counts = news_df.groupby(["date", "sentiment_class"]).size().unstack(fill_value=0)
    for col in ["positive", "negative", "neutral"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts.rename(columns={
        "positive": "positive_count", "negative": "negative_count", "neutral": "neutral_count"
    })[["positive_count", "negative_count", "neutral_count"]].reset_index()

    daily = grouped.merge(counts, on="date", how="left")
    daily["ticker"] = ticker
    daily = daily[[
        "date", "ticker", "headline_count", "avg_sentiment",
        "positive_count", "negative_count", "neutral_count"
    ]]
    return daily


def main():
    init_db()
    news_path = config.DATA_NEWS_DIR / f"{config.TICKER}_news_raw.csv"
    if not news_path.exists():
        print(f"[sentiment_analysis] {news_path} not found. Run news_fetcher.py first.")
        return

    news_df = pd.read_csv(news_path)
    news_df = score_headlines(news_df)
    news_df.to_csv(config.DATA_NEWS_DIR / f"{config.TICKER}_news_scored.csv", index=False)

    daily = aggregate_daily_sentiment(news_df)
    daily.to_csv(config.DATA_PROCESSED_DIR / f"{config.TICKER}_daily_sentiment.csv", index=False)
    if not daily.empty:
        save_dataframe(daily, table_name="news_sentiment", if_exists="append")
    print("[sentiment_analysis] Done.")


if __name__ == "__main__":
    main()
