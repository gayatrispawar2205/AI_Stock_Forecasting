"""
config.py
---------
Central configuration for the AI Stock Forecasting project.
Change TICKER / DATE ranges / API keys here — nowhere else.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_NEWS_DIR = ROOT_DIR / "data" / "news"
DATABASE_DIR = ROOT_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "stock.db"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_NEWS_DIR, DATABASE_DIR,
          MODELS_DIR, PLOTS_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Stock settings
# ---------------------------------------------------------------------------
TICKER = os.getenv("STOCK_TICKER", "AAPL")          # change to TSLA, MSFT, NVDA, etc.
COMPANY_NAME = "Apple Inc."                          # used for news search query
START_DATE = "2018-01-01"
END_DATE = None                                      # None = up to today

# ---------------------------------------------------------------------------
# News / Sentiment settings
# ---------------------------------------------------------------------------
# Get a free key at https://newsapi.org  (set as environment variable, NOT hardcoded)
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

# NewsAPI's free tier only returns the last 30 days of articles.
# For older/backfilled history we fall back to synthetic-neutral sentiment
# (documented clearly in README) unless you supply your own archive.
NEWS_LOOKBACK_DAYS = 29

# Sentiment engine: "vader" (fast, no download) or "finbert" (better, heavier)
SENTIMENT_ENGINE = os.getenv("SENTIMENT_ENGINE", "vader")

# ---------------------------------------------------------------------------
# Modeling settings
# ---------------------------------------------------------------------------
TARGET_COL = "Target_Next_Close"
TEST_SIZE_RATIO = 0.15          # last 15% of the timeline held out for testing
N_SPLITS_CV = 5                 # TimeSeriesSplit folds for cross-validation
RANDOM_STATE = 42

MODEL_FILENAMES = {
    "linear_regression": MODELS_DIR / "linear_regression.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
    "xgboost": MODELS_DIR / "xgboost.joblib",
    "scaler": MODELS_DIR / "feature_scaler.joblib",
    "feature_list": MODELS_DIR / "feature_list.joblib",
}
