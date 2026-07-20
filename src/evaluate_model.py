"""
evaluate_model.py
--------------------
Loads the saved test-set predictions and trained models to produce:
    - A metrics comparison table (MAE, RMSE, R2, MAPE)
    - Actual vs predicted plot (best model)
    - Feature importance plot (tree-based models)

Run directly:
    python src/evaluate_model.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent))
import config


def load_results(ticker: str = config.TICKER) -> pd.DataFrame:
    path = config.REPORTS_DIR / f"{ticker}_model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train_model.py first.")
    return pd.read_csv(path, index_col=0)


def plot_actual_vs_predicted(ticker: str = config.TICKER, best_model: str = None):
    preds_path = config.PREDICTIONS_DIR / f"{ticker}_test_predictions.csv"
    df = pd.read_csv(preds_path, parse_dates=["date"])

    if best_model is None:
        results = load_results(ticker)
        best_model = results["test_RMSE"].idxmin()

    plt.figure(figsize=(12, 6))
    plt.plot(df["date"], df["actual_close"], label="Actual Close", linewidth=2)
    plt.plot(df["date"], df[f"pred_{best_model}"], label=f"Predicted ({best_model})",
              linewidth=2, linestyle="--")
    plt.title(f"{ticker}: Actual vs Predicted Next-Day Close ({best_model})")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    out_path = config.PLOTS_DIR / f"{ticker}_actual_vs_predicted.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[evaluate_model] Saved plot -> {out_path}")
    return best_model


def plot_feature_importance(ticker: str = config.TICKER, model_name: str = "xgboost"):
    model_path = config.MODEL_FILENAMES.get(model_name)
    if model_path is None or not Path(model_path).exists():
        print(f"[evaluate_model] Model '{model_name}' not found, skipping importance plot.")
        return

    model = joblib.load(model_path)
    feature_cols = joblib.load(config.MODEL_FILENAMES["feature_list"])

    if not hasattr(model, "feature_importances_"):
        print(f"[evaluate_model] '{model_name}' has no feature_importances_, skipping.")
        return

    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=True).tail(15)

    plt.figure(figsize=(9, 7))
    importances.plot(kind="barh")
    plt.title(f"{ticker}: Top 15 Feature Importances ({model_name})")
    plt.xlabel("Importance")
    plt.tight_layout()
    out_path = config.PLOTS_DIR / f"{ticker}_feature_importance_{model_name}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[evaluate_model] Saved plot -> {out_path}")


def main():
    results = load_results()
    print("\n=== Model Comparison ===")
    print(results.round(4))

    best_model = results["test_RMSE"].idxmin()
    print(f"\nBest model by test RMSE: {best_model}")

    plot_actual_vs_predicted(best_model=best_model)
    plot_feature_importance(model_name="xgboost")
    plot_feature_importance(model_name="random_forest")


if __name__ == "__main__":
    main()
