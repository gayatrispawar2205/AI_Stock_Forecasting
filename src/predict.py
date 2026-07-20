"""
predict.py
------------
Uses the most recent row of engineered features to predict TOMORROW's
closing price with all three trained models.

Run directly:
    python src/predict.py
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config
from database import save_dataframe, init_db


def load_latest_features(ticker: str = config.TICKER) -> pd.DataFrame:
    path = config.DATA_PROCESSED_DIR / f"{ticker}_features.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df.tail(1)


def predict_next_close(ticker: str = config.TICKER) -> dict:
    latest = load_latest_features(ticker)
    feature_cols = joblib.load(config.MODEL_FILENAMES["feature_list"])
    scaler = joblib.load(config.MODEL_FILENAMES["scaler"])

    X_latest = scaler.transform(latest[feature_cols].values)

    predictions = {}
    for name in ["linear_regression", "random_forest", "xgboost"]:
        model = joblib.load(config.MODEL_FILENAMES[name])
        predictions[name] = float(model.predict(X_latest)[0])

    last_known_date = latest["date"].iloc[0]
    last_known_close = float(latest["close"].iloc[0])
    next_date = (pd.Timestamp(last_known_date) + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")

    result = {
        "ticker": ticker,
        "last_known_date": str(last_known_date.date()),
        "last_known_close": last_known_close,
        "prediction_for_date": next_date,
        "predictions": predictions,
    }
    return result


def save_prediction_to_db(result: dict):
    init_db()
    rows = []
    ts = datetime.utcnow().isoformat()
    for model_name, pred in result["predictions"].items():
        rows.append({
            "run_timestamp": ts,
            "ticker": result["ticker"],
            "model_name": model_name,
            "prediction_for_date": result["prediction_for_date"],
            "predicted_close": pred,
            "actual_close": None,
        })
    df = pd.DataFrame(rows)
    save_dataframe(df, table_name="model_predictions", if_exists="append")


def main():
    result = predict_next_close()
    print(f"\n[predict] {result['ticker']} — last close on {result['last_known_date']}: "
          f"${result['last_known_close']:.2f}")
    print(f"[predict] Predicted close for {result['prediction_for_date']}:")
    for model_name, pred in result["predictions"].items():
        change = pred - result["last_known_close"]
        pct = change / result["last_known_close"] * 100
        print(f"    {model_name:>18}: ${pred:.2f}  ({change:+.2f}, {pct:+.2f}%)")

    save_prediction_to_db(result)


if __name__ == "__main__":
    main()
