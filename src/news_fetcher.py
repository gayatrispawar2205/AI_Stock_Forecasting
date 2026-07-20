"""
news_fetcher.py
-----------------
Fetches financial news headlines relevant to the target company using
NewsAPI (https://newsapi.org). Free tier only covers the last ~29 days,
which is a well-known and documented limitation — we handle it gracefully
by clearly logging when historical sentiment falls back to neutral.

Run directly:
    python src/news_fetcher.py
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

import requests
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config

NEWSAPI_URL = "https://newsapi.org/v2/everything"


def fetch_news(query: str = config.COMPANY_NAME,
                api_key: str = config.NEWSAPI_KEY,
                days_back: int = config.NEWS_LOOKBACK_DAYS,
                page_size: int = 100) -> pd.DataFrame:
    """Fetch recent news articles mentioning `query` via NewsAPI."""
    if not api_key:
        print("[news_fetcher] WARNING: No NEWSAPI_KEY set. "
              "Get a free key at https://newsapi.org and set it as an "
              "environment variable: export NEWSAPI_KEY=your_key_here")
        return pd.DataFrame(columns=["date", "title", "description", "source"])

    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    to_date = datetime.utcnow().strftime("%Y-%m-%d")

    all_articles = []
    page = 1
    while True:
        params = {
            "q": query,
            "from": from_date,
            "to": to_date,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": page_size,
            "page": page,
            "apiKey": api_key,
        }
        resp = requests.get(NEWSAPI_URL, params=params, timeout=30)
        if resp.status_code != 200:
            print(f"[news_fetcher] API error {resp.status_code}: {resp.text[:200]}")
            break

        data = resp.json()
        articles = data.get("articles", [])
        if not articles:
            break

        all_articles.extend(articles)
        total_results = data.get("totalResults", 0)
        if page * page_size >= total_results or page >= 5:  # cap pages to stay polite
            break
        page += 1
        time.sleep(1)

    if not all_articles:
        print("[news_fetcher] No articles retrieved.")
        return pd.DataFrame(columns=["date", "title", "description", "source"])

    rows = []
    for a in all_articles:
        rows.append({
            "date": a["publishedAt"][:10] if a.get("publishedAt") else None,
            "title": a.get("title", ""),
            "description": a.get("description", "") or "",
            "source": (a.get("source") or {}).get("name", ""),
        })

    df = pd.DataFrame(rows).dropna(subset=["date"])
    print(f"[news_fetcher] Retrieved {len(df)} articles for '{query}'.")
    return df


def save_news_csv(df: pd.DataFrame, ticker: str = config.TICKER) -> Path:
    path = config.DATA_NEWS_DIR / f"{ticker}_news_raw.csv"
    df.to_csv(path, index=False)
    print(f"[news_fetcher] Saved raw news CSV -> {path}")
    return path


def main():
    df = fetch_news()
    save_news_csv(df)


if __name__ == "__main__":
    main()
