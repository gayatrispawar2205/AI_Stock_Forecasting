"""
data_loader.py
---------------
Downloads historical OHLCV stock data using yfinance and saves it
both as a raw CSV (data/raw/) and into the SQLite database.

Run directly:
    python src/data_loader.py
"""

import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.append(str(Path(__file__).resolve().parent))
import config
from database import init_db, save_dataframe


def download_stock_data(ticker: str = config.TICKER,
                         start: str = config.START_DATE,
                         end: str = config.END_DATE) -> pd.DataFrame:
    """Download historical OHLCV data for `ticker` using yfinance."""
    print(f"[data_loader] Downloading {ticker} from {start} to {end or 'today'} ...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(
            f"No data returned for {ticker}. Check the ticker symbol or your "
            f"internet connection."
        )

    # yfinance sometimes returns a MultiIndex column (Price, Ticker) — flatten it.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    df = df.rename(columns={
        "Date": "date", "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["ticker"] = ticker

    df = df[["date", "ticker", "open", "high", "low", "close", "volume"]]
    df = df.sort_values("date").reset_index(drop=True)

    print(f"[data_loader] Downloaded {len(df)} rows.")
    return df


def save_raw_csv(df: pd.DataFrame, ticker: str = config.TICKER) -> Path:
    path = config.DATA_RAW_DIR / f"{ticker}_ohlcv.csv"
    df.to_csv(path, index=False)
    print(f"[data_loader] Saved raw CSV -> {path}")
    return path


def main():
    init_db()
    df = download_stock_data()
    save_raw_csv(df)
    save_dataframe(df, table_name="stock_prices", if_exists="replace")
    print("[data_loader] Done.")


if __name__ == "__main__":
    main()
