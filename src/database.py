"""
database.py
------------
Lightweight SQLite helper layer used across the pipeline.
Tables:
    stock_prices        -> raw OHLCV data
    news_sentiment       -> daily aggregated news sentiment
    model_predictions    -> stored predictions for the dashboard/history
"""

import sqlite3
import sys
from pathlib import Path
from contextlib import contextmanager

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config


@contextmanager
def get_connection():
    conn = sqlite3.connect(config.DATABASE_PATH)
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create tables if they don't already exist."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS stock_prices (
                date TEXT,
                ticker TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                PRIMARY KEY (date, ticker)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS news_sentiment (
                date TEXT,
                ticker TEXT,
                headline_count INTEGER,
                avg_sentiment REAL,
                positive_count INTEGER,
                negative_count INTEGER,
                neutral_count INTEGER,
                PRIMARY KEY (date, ticker)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_predictions (
                run_timestamp TEXT,
                ticker TEXT,
                model_name TEXT,
                prediction_for_date TEXT,
                predicted_close REAL,
                actual_close REAL
            )
        """)
        conn.commit()
    print(f"[database] Initialized database at {config.DATABASE_PATH}")


def save_dataframe(df: pd.DataFrame, table_name: str, if_exists: str = "append"):
    """Save a DataFrame to a table, handling primary-key style upserts crudely
    by replacing overlapping rows (delete matching date/ticker, then insert)."""
    with get_connection() as conn:
        if if_exists == "replace":
            df.to_sql(table_name, conn, if_exists="replace", index=False)
        else:
            # Upsert-ish behaviour: remove existing rows for the same
            # (date, ticker) pairs, then append fresh ones.
            if {"date", "ticker"}.issubset(df.columns):
                cur = conn.cursor()
                tables = pd.read_sql(
                    "SELECT name FROM sqlite_master WHERE type='table'", conn
                )["name"].tolist()
                if table_name in tables:
                    dates = tuple(df["date"].unique())
                    ticker = df["ticker"].iloc[0] if len(df) else None
                    if len(dates) == 1:
                        cur.execute(
                            f"DELETE FROM {table_name} WHERE date = ? AND ticker = ?",
                            (dates[0], ticker),
                        )
                    else:
                        placeholders = ",".join("?" * len(dates))
                        cur.execute(
                            f"DELETE FROM {table_name} WHERE date IN ({placeholders}) AND ticker = ?",
                            (*dates, ticker),
                        )
                    conn.commit()
            df.to_sql(table_name, conn, if_exists="append", index=False)
    print(f"[database] Saved {len(df)} rows -> table '{table_name}'")


def load_table(table_name: str) -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql(f"SELECT * FROM {table_name}", conn)


def table_exists(table_name: str) -> bool:
    with get_connection() as conn:
        res = pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            conn, params=(table_name,)
        )
    return len(res) > 0


if __name__ == "__main__":
    init_db()
