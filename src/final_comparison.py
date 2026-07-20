"""
final_comparison.py
----------------------
Aggregates results from train_model.py, lstm_model.py, and ablation_study.py
into one master comparison table — the single table you'd put in a research
report's "Results" section.

Run AFTER train_model.py, lstm_model.py (optional), and ablation_study.py.

Run:
    python src/final_comparison.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config


def build_master_table(ticker: str = config.TICKER) -> pd.DataFrame:
    rows = []

    # Classical models (train_model.py)
    classical_path = config.REPORTS_DIR / f"{ticker}_model_comparison.csv"
    if classical_path.exists():
        classical = pd.read_csv(classical_path, index_col=0)
        for model_name, r in classical.iterrows():
            rows.append({
                "model": model_name, "feature_set": "full_with_sentiment",
                "MAE": r["test_MAE"], "RMSE": r["test_RMSE"],
                "R2": r["test_R2"], "MAPE": r["test_MAPE"],
            })

    # LSTM (lstm_model.py) — optional, requires torch
    lstm_path = config.REPORTS_DIR / f"{ticker}_lstm_metrics.csv"
    if lstm_path.exists():
        lstm = pd.read_csv(lstm_path, index_col=0)
        for model_name, r in lstm.iterrows():
            rows.append({
                "model": model_name, "feature_set": "full_with_sentiment",
                "MAE": r["test_MAE"], "RMSE": r["test_RMSE"],
                "R2": r["test_R2"], "MAPE": r["test_MAPE"],
            })

    # Ablation study (ablation_study.py) — includes technical-only variants
    ablation_path = config.REPORTS_DIR / f"{ticker}_ablation_study.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        for _, r in ablation.iterrows():
            rows.append({
                "model": r["model"], "feature_set": r["variant"],
                "MAE": r["MAE"], "RMSE": r["RMSE"],
                "R2": r["R2"], "MAPE": r["MAPE"],
                "dm_p_value_vs_technical_only": r.get("dm_p_value"),
            })

    if not rows:
        raise RuntimeError(
            "No results found. Run train_model.py (and optionally "
            "lstm_model.py, ablation_study.py) first."
        )

    df = pd.DataFrame(rows).drop_duplicates(
        subset=["model", "feature_set"], keep="last"
    ).sort_values("RMSE").reset_index(drop=True)
    return df


def main():
    df = build_master_table()
    out_path = config.REPORTS_DIR / f"{config.TICKER}_final_master_comparison.csv"
    df.to_csv(out_path, index=False)

    print("\n=== FINAL MASTER COMPARISON TABLE ===\n")
    print(df.round(4).to_string(index=False))
    print(f"\nSaved -> {out_path}")
    print(f"\nBest overall model: {df.iloc[0]['model']} "
          f"({df.iloc[0]['feature_set']}), RMSE={df.iloc[0]['RMSE']:.4f}")


if __name__ == "__main__":
    main()
