"""
lstm_model.py
---------------
A sequence model (LSTM) baseline, trained on rolling windows of past
days rather than a single day's snapshot of features. Included because a
credible research-style comparison should include at least one model that
can exploit temporal order directly, not only models that treat each day
as an independent feature vector (as Linear Regression / Random Forest /
XGBoost do here).

This is deliberately kept small and CPU-friendly — the dataset (a few
hundred to ~2000 trading days) does not warrant a large network, and an
oversized LSTM would overfit and be a worse, not better, baseline.

Requires PyTorch (CPU is fine): pip install torch --index-url
https://download.pytorch.org/whl/cpu

Run:
    python src/lstm_model.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parent))
import config
from train_model import load_features, get_feature_columns, chronological_split

SEQUENCE_LENGTH = 20  # trading days of lookback per sample (~1 month)


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError as e:
        raise ImportError(
            "PyTorch is required for lstm_model.py. Install the CPU build with:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from e


def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = SEQUENCE_LENGTH):
    """Convert a (n_days, n_features) matrix into (n_samples, seq_len, n_features)
    sliding-window sequences.

    Window i covers days [i - seq_len + 1, i] INCLUSIVE — i.e. it ends on the
    most recent day of known data — and is paired with y[i], which (since
    feature_engineering.py already shifts the target by -1) is the closing
    price on day i+1. This mirrors exactly what the tree-based models see:
    "given everything known through today, predict tomorrow's close."
    Excluding day i's own features from the window (an earlier off-by-one)
    would silently throw away the most recent day of information.
    """
    X_seq, y_seq = [], []
    for i in range(seq_len - 1, len(X)):
        X_seq.append(X[i - seq_len + 1: i + 1])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def build_model(n_features: int, hidden_size: int = 32, num_layers: int = 1):
    torch, nn = _require_torch()

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features, hidden_size=hidden_size,
                num_layers=num_layers, batch_first=True, dropout=0.0,
            )
            self.dropout = nn.Dropout(0.2)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            last_step = out[:, -1, :]
            return self.fc(self.dropout(last_step)).squeeze(-1)

    return LSTMForecaster()


def train_lstm(ticker: str = config.TICKER, epochs: int = 60, lr: float = 1e-3,
               batch_size: int = 16, seq_len: int = SEQUENCE_LENGTH, verbose: bool = True):
    torch, nn = _require_torch()

    df = load_features(ticker)
    feature_cols = get_feature_columns(df)
    train_df, test_df = chronological_split(df)

    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(train_df[feature_cols].values)
    X_test_raw = scaler.transform(test_df[feature_cols].values)
    y_train_raw = train_df[config.TARGET_COL].values
    y_test_raw = test_df[config.TARGET_COL].values

    # Build sequences WITHIN each split only — never let a training window
    # span across the train/test boundary (would leak future info).
    X_train_seq, y_train_seq = make_sequences(X_train_raw, y_train_raw, seq_len)
    X_test_seq, y_test_seq = make_sequences(X_test_raw, y_test_raw, seq_len)

    if len(X_train_seq) < 10 or len(X_test_seq) < 5:
        raise ValueError(
            f"Not enough data for sequence length {seq_len}. "
            f"Train sequences: {len(X_train_seq)}, Test sequences: {len(X_test_seq)}. "
            f"Use a longer date range or a smaller SEQUENCE_LENGTH."
        )

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
    y_test_t = torch.tensor(y_test_seq, dtype=torch.float32)

    model = build_model(n_features=len(feature_cols))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    n_train = len(X_train_t)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)  # shuffling SAMPLES (not time) within an
        # epoch is standard SGD practice and does not leak future info, since
        # each sample's window is already fixed in chronological order.
        epoch_loss = 0.0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_train_t[idx], y_train_t[idx]
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n_train

        if verbose and (epoch % 10 == 0 or epoch == 1):
            model.eval()
            with torch.no_grad():
                test_preds = model(X_test_t)
                test_loss = loss_fn(test_preds, y_test_t).item()
            print(f"  Epoch {epoch:3d}/{epochs}  train_MSE={epoch_loss:.4f}  test_MSE={test_loss:.4f}")

    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t).numpy()

    mae = mean_absolute_error(y_test_seq, test_preds)
    rmse = mean_squared_error(y_test_seq, test_preds) ** 0.5
    r2 = r2_score(y_test_seq, test_preds)
    mape = float(np.mean(np.abs((y_test_seq - test_preds) / y_test_seq)) * 100)

    metrics = {"test_MAE": mae, "test_RMSE": rmse, "test_R2": r2, "test_MAPE": mape}
    print(f"\n[lstm_model] Test MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f} MAPE={mape:.2f}%")

    # Save predictions aligned with their dates (offset by seq_len-1 since the
    # first seq_len-1 rows of the test split can't form a full window)
    test_dates = test_df["date"].values[seq_len - 1:]
    pred_df = pd.DataFrame({
        "date": test_dates, "actual_close": y_test_seq, "pred_lstm": test_preds,
    })
    pred_df.to_csv(config.PREDICTIONS_DIR / f"{ticker}_lstm_test_predictions.csv", index=False)

    metrics_df = pd.DataFrame([metrics], index=["lstm"])
    metrics_df.to_csv(config.REPORTS_DIR / f"{ticker}_lstm_metrics.csv")

    model_path = config.MODELS_DIR / "lstm_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"[lstm_model] Saved model -> {model_path}")
    print(f"[lstm_model] Saved metrics -> {config.REPORTS_DIR / f'{ticker}_lstm_metrics.csv'}")

    return metrics, pred_df


if __name__ == "__main__":
    train_lstm()
