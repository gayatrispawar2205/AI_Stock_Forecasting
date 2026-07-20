"""
ablation_study.py
--------------------
THE CORE RESEARCH CONTRIBUTION OF THIS PROJECT.

Research question:
    Does news-sentiment information provide statistically significant
    incremental predictive power for next-day closing price, beyond what
    is already captured by price/volume-derived technical indicators?

Design:
    For each model family (Random Forest, XGBoost), train two variants on
    an IDENTICAL chronological train/test split:
        (A) "Full"       — technical indicators + news sentiment features
        (B) "No-sentiment" — technical indicators only

    Compare their held-out test errors using:
        - Point estimates: MAE, RMSE, R², MAPE
        - Diebold-Mariano test on the paired squared-error series
          (H0: no difference in forecast accuracy)
        - Wilcoxon signed-rank test as a distribution-free robustness check

    A model with sentiment that is NOT significantly better than its
    no-sentiment counterpart is an honest, reportable null result — and
    reporting null results correctly is itself part of doing this
    rigorously, rather than only ever reporting favorable comparisons.

Run:
    python src/ablation_study.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parent))
import config
from train_model import load_features, chronological_split
from statistical_tests import diebold_mariano_test, wilcoxon_test

SENTIMENT_COLS = [
    "headline_count", "avg_sentiment", "positive_count", "negative_count",
    "neutral_count", "Sentiment_MA_3", "Sentiment_MA_7",
]
NON_FEATURE_COLS = {"date", "ticker", config.TARGET_COL}


def get_feature_sets(df: pd.DataFrame):
    all_features = [c for c in df.columns if c not in NON_FEATURE_COLS]
    sentiment_present = [c for c in SENTIMENT_COLS if c in all_features]
    no_sentiment_features = [c for c in all_features if c not in sentiment_present]
    return all_features, no_sentiment_features, sentiment_present


def fit_and_score(model_ctor, X_train, y_train, X_test, y_test):
    model = model_ctor()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": mean_squared_error(y_test, preds) ** 0.5,
        "R2": r2_score(y_test, preds),
        "MAPE": float(np.mean(np.abs((y_test - preds) / y_test)) * 100),
    }
    return preds, metrics


def run_ablation(ticker: str = config.TICKER) -> pd.DataFrame:
    df = load_features(ticker)
    all_features, no_sent_features, sent_features = get_feature_sets(df)

    if not sent_features:
        raise RuntimeError(
            "No sentiment columns found in the feature set — run the full "
            "pipeline (news_fetcher.py -> sentiment_analysis.py -> "
            "feature_engineering.py) before the ablation study."
        )

    print(f"[ablation] Sentiment features under test: {sent_features}")
    print(f"[ablation] Technical-only baseline uses {len(no_sent_features)} features")
    print(f"[ablation] Full model uses {len(all_features)} features")

    train_df, test_df = chronological_split(df)
    y_train = train_df[config.TARGET_COL].values
    y_test = test_df[config.TARGET_COL].values

    model_ctors = {
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=config.RANDOM_STATE, n_jobs=-1),
        "xgboost": lambda: XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            random_state=config.RANDOM_STATE, n_jobs=-1),
    }

    rows = []
    detailed_predictions = {}

    for model_name, ctor in model_ctors.items():
        print(f"\n[ablation] === {model_name} ===")

        results_variant = {}
        preds_variant = {}
        for variant, feats in [("full_with_sentiment", all_features),
                                ("technical_only", no_sent_features)]:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(train_df[feats].values)
            X_test = scaler.transform(test_df[feats].values)

            preds, metrics = fit_and_score(ctor, X_train, y_train, X_test, y_test)
            results_variant[variant] = metrics
            preds_variant[variant] = preds
            print(f"  {variant:22s}: MAE={metrics['MAE']:.4f} "
                  f"RMSE={metrics['RMSE']:.4f} R2={metrics['R2']:.4f} "
                  f"MAPE={metrics['MAPE']:.2f}%")

        # --- Statistical significance: does sentiment help? -------------
        dm_result = diebold_mariano_test(
            actual=y_test,
            pred1=preds_variant["technical_only"],
            pred2=preds_variant["full_with_sentiment"],
            loss="squared",
        )
        sq_err_no_sent = (y_test - preds_variant["technical_only"]) ** 2
        sq_err_full = (y_test - preds_variant["full_with_sentiment"]) ** 2
        wilcoxon_result = wilcoxon_test(sq_err_no_sent, sq_err_full)

        print(f"  Diebold-Mariano p-value: {dm_result['p_value']:.4f} "
              f"({dm_result['favored_model']})")
        print(f"  Wilcoxon signed-rank p-value: {wilcoxon_result['p_value']}")

        for variant, metrics in results_variant.items():
            rows.append({
                "model": model_name, "variant": variant, **metrics,
                "dm_p_value": dm_result["p_value"],
                "dm_favored": dm_result["favored_model"],
                "wilcoxon_p_value": wilcoxon_result["p_value"],
            })

        detailed_predictions[model_name] = pd.DataFrame({
            "date": test_df["date"].values,
            "actual": y_test,
            "pred_full_with_sentiment": preds_variant["full_with_sentiment"],
            "pred_technical_only": preds_variant["technical_only"],
        })

    results_df = pd.DataFrame(rows)
    out_path = config.REPORTS_DIR / f"{ticker}_ablation_study.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n[ablation] Saved ablation results -> {out_path}")

    for model_name, pred_df in detailed_predictions.items():
        pred_df.to_csv(
            config.PREDICTIONS_DIR / f"{ticker}_ablation_{model_name}_predictions.csv",
            index=False,
        )

    _print_research_summary(results_df)
    return results_df


def _print_research_summary(results_df: pd.DataFrame):
    print("\n" + "=" * 78)
    print("RESEARCH SUMMARY: Does news sentiment improve next-day price forecasts?")
    print("=" * 78)
    for model_name in results_df["model"].unique():
        sub = results_df[results_df["model"] == model_name]
        full = sub[sub["variant"] == "full_with_sentiment"].iloc[0]
        tech = sub[sub["variant"] == "technical_only"].iloc[0]
        rmse_delta = tech["RMSE"] - full["RMSE"]
        pct_improvement = (rmse_delta / tech["RMSE"]) * 100
        significant = full["dm_p_value"] < 0.05

        verdict = (
            "STATISTICALLY SIGNIFICANT" if significant else
            "NOT statistically significant (null result)"
        )
        print(f"\n{model_name}:")
        print(f"  RMSE with sentiment:    {full['RMSE']:.4f}")
        print(f"  RMSE technical-only:    {tech['RMSE']:.4f}")
        print(f"  Change:                 {rmse_delta:+.4f} ({pct_improvement:+.2f}%)")
        print(f"  Diebold-Mariano p-value: {full['dm_p_value']:.4f} -> {verdict}")
    print("\n" + "=" * 78)


if __name__ == "__main__":
    run_ablation()
