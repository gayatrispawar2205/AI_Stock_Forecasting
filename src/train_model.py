"""
train_model.py
-----------------
Trains Linear Regression, Random Forest, and XGBoost models to predict
next-day closing price, using proper TIME-SERIES validation:

  - No random shuffling (would leak future info into training).
  - TimeSeriesSplit cross-validation for model comparison.
  - A final chronological train/test split (last N% of days held out)
    for the reported "real" test metrics.

Run directly:
    python src/train_model.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parent))
import config

NON_FEATURE_COLS = {"date", "ticker", config.TARGET_COL}


def load_features(ticker: str = config.TICKER) -> pd.DataFrame:
    path = config.DATA_PROCESSED_DIR / f"{ticker}_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run feature_engineering.py first.")
    return pd.read_csv(path, parse_dates=["date"])


def chronological_split(df: pd.DataFrame, test_ratio: float = config.TEST_SIZE_RATIO):
    """Split strictly by time — train on the earlier segment, test on the
    most recent segment. This mirrors how the model would really be used
    (predicting the future from the past), avoiding lookahead bias."""
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df


def get_feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def cross_validate_model(model, X: np.ndarray, y: np.ndarray, n_splits: int = config.N_SPLITS_CV):
    """TimeSeriesSplit cross-validation: each fold trains only on data that
    chronologically precedes the validation fold — never on future data."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_rmses = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = mean_squared_error(y_val, preds) ** 0.5
        fold_rmses.append(rmse)
        print(f"    Fold {fold}/{n_splits} RMSE: {rmse:.4f}")
    return fold_rmses


def train_all_models(ticker: str = config.TICKER):
    df = load_features(ticker)
    feature_cols = get_feature_columns(df)

    train_df, test_df = chronological_split(df)
    print(f"[train_model] Train: {len(train_df)} rows | Test: {len(test_df)} rows "
          f"(chronological split, most recent {config.TEST_SIZE_RATIO:.0%} held out)")

    X_train_raw = train_df[feature_cols].values
    y_train = train_df[config.TARGET_COL].values
    X_test_raw = test_df[feature_cols].values
    y_test = test_df[config.TARGET_COL].values

    # Scale features (fit on train only — no leakage from test set)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=config.RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            random_state=config.RANDOM_STATE, n_jobs=-1
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n[train_model] === {name} ===")
        print("  Running TimeSeriesSplit cross-validation...")
        cv_rmses = cross_validate_model(model, X_train, y_train)
        print(f"  Mean CV RMSE: {np.mean(cv_rmses):.4f} (+/- {np.std(cv_rmses):.4f})")

        # Fit final model on the FULL training set
        model.fit(X_train, y_train)
        test_preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, test_preds)
        rmse = mean_squared_error(y_test, test_preds) ** 0.5
        r2 = r2_score(y_test, test_preds)
        mape = float(np.mean(np.abs((y_test - test_preds) / y_test)) * 100)

        results[name] = {
            "cv_rmse_mean": float(np.mean(cv_rmses)),
            "cv_rmse_std": float(np.std(cv_rmses)),
            "test_MAE": mae, "test_RMSE": rmse, "test_R2": r2, "test_MAPE": mape,
        }
        print(f"  Test MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}  MAPE={mape:.2f}%")

        joblib.dump(model, config.MODEL_FILENAMES[name])

    joblib.dump(scaler, config.MODEL_FILENAMES["scaler"])
    joblib.dump(feature_cols, config.MODEL_FILENAMES["feature_list"])

    # Save test set (with dates) for evaluate_model.py plotting
    test_out = test_df[["date"]].copy()
    test_out["actual_close"] = y_test
    for name, model in models.items():
        test_out[f"pred_{name}"] = model.predict(X_test)
    test_out.to_csv(config.PREDICTIONS_DIR / f"{ticker}_test_predictions.csv", index=False)

    results_df = pd.DataFrame(results).T
    results_df.to_csv(config.REPORTS_DIR / f"{ticker}_model_comparison.csv")
    print(f"\n[train_model] Saved model comparison -> "
          f"{config.REPORTS_DIR / f'{ticker}_model_comparison.csv'}")
    print("[train_model] Saved trained models -> models/")

    return results_df


if __name__ == "__main__":
    train_all_models()
