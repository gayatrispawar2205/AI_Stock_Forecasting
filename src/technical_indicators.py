"""
technical_indicators.py
-------------------------
Pure-pandas implementations of common technical indicators.
No TA-Lib dependency required (keeps install painless on any OS).

All functions take a DataFrame with columns:
    ['date', 'open', 'high', 'low', 'close', 'volume']
and return the DataFrame with new indicator columns appended.
"""

import numpy as np
import pandas as pd


def add_sma(df: pd.DataFrame, windows=(10, 20, 50)) -> pd.DataFrame:
    for w in windows:
        df[f"SMA_{w}"] = df["close"].rolling(window=w, min_periods=w).mean()
    return df


def add_ema(df: pd.DataFrame, windows=(12, 26)) -> pd.DataFrame:
    for w in windows:
        df[f"EMA_{w}"] = df["close"].ewm(span=w, adjust=False).mean()
    return df


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    df[f"RSI_{window}"] = rsi
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    df["MACD"] = macd_line
    df["MACD_Signal"] = signal_line
    df["MACD_Hist"] = macd_line - signal_line
    return df


def add_bollinger_bands(df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    sma = df["close"].rolling(window=window, min_periods=window).mean()
    std = df["close"].rolling(window=window, min_periods=window).std()

    df[f"BB_Middle_{window}"] = sma
    df[f"BB_Upper_{window}"] = sma + num_std * std
    df[f"BB_Lower_{window}"] = sma - num_std * std
    df[f"BB_Width_{window}"] = df[f"BB_Upper_{window}"] - df[f"BB_Lower_{window}"]
    return df


def add_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df[f"ATR_{window}"] = true_range.rolling(window=window, min_periods=window).mean()
    return df


def add_obv(df: pd.DataFrame) -> pd.DataFrame:
    direction = np.sign(df["close"].diff()).fillna(0)
    df["OBV"] = (direction * df["volume"]).cumsum()
    return df


def add_returns_and_lags(df: pd.DataFrame, lags=(1, 2, 3, 5)) -> pd.DataFrame:
    """Daily return + lagged close prices — strong, simple predictive signals."""
    df["Daily_Return"] = df["close"].pct_change()
    for lag in lags:
        df[f"Close_Lag_{lag}"] = df["close"].shift(lag)
        df[f"Return_Lag_{lag}"] = df["Daily_Return"].shift(lag)
    df["Volatility_10"] = df["Daily_Return"].rolling(window=10, min_periods=10).std()
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper: apply every indicator in one call."""
    df = df.copy()
    df = add_sma(df)
    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_obv(df)
    df = add_returns_and_lags(df)
    return df


if __name__ == "__main__":
    # Quick smoke test using synthetic data
    dates = pd.date_range("2023-01-01", periods=100)
    rng = np.random.default_rng(42)
    close = 100 + np.cumsum(rng.normal(0, 1, size=100))
    demo = pd.DataFrame({
        "date": dates,
        "open": close + rng.normal(0, 0.5, 100),
        "high": close + abs(rng.normal(1, 0.5, 100)),
        "low": close - abs(rng.normal(1, 0.5, 100)),
        "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, 100),
    })
    demo = add_all_indicators(demo)
    print(demo.tail())
