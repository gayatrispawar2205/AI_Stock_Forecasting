"""
run_pipeline.py
------------------
Convenience script to run the entire pipeline end-to-end:

    1. Download stock prices                          (data_loader.py)
    2. Fetch financial news                             (news_fetcher.py)
    3. Score news sentiment                              (sentiment_analysis.py)
    4. Build engineered features                          (feature_engineering.py)
    5. Train models (Linear Regression, RF, XGBoost)       (train_model.py)
    6. Evaluate models                                      (evaluate_model.py)
    7. Ablation study: is sentiment significant?             (ablation_study.py)
    8. [optional] Train LSTM sequence-model baseline           (lstm_model.py)
    9. Predict tomorrow's close + master comparison table       (predict.py, final_comparison.py)

Run:
    python src/run_pipeline.py            # classical pipeline + ablation study
    python src/run_pipeline.py --lstm      # also trains the LSTM baseline (needs torch)
"""

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import argparse

import data_loader
import news_fetcher
import sentiment_analysis
import feature_engineering
import train_model
import evaluate_model
import predict
import ablation_study
import final_comparison


def run_step(name, fn):
    print("\n" + "=" * 70)
    print(f"STEP: {name}")
    print("=" * 70)
    start = time.time()
    fn()
    print(f"[run_pipeline] '{name}' completed in {time.time() - start:.1f}s")


def main(include_lstm: bool = False):
    run_step("1/9 Download stock prices", data_loader.main)
    run_step("2/9 Fetch financial news", news_fetcher.main)
    run_step("3/9 Score news sentiment", sentiment_analysis.main)
    run_step("4/9 Build engineered features", feature_engineering.main)
    run_step("5/9 Train models", train_model.train_all_models)
    run_step("6/9 Evaluate models", evaluate_model.main)
    run_step("7/9 Ablation study (sentiment significance test)", ablation_study.run_ablation)

    if include_lstm:
        import lstm_model
        run_step("8/9 Train LSTM sequence-model baseline", lstm_model.train_lstm)
    else:
        print("\n[run_pipeline] Skipping LSTM step (requires torch; "
              "rerun with --lstm to include it).")

    run_step("9/9 Predict next close + build master comparison table", predict.main)
    final_comparison.main()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE. Launch the dashboard with:")
    print("    streamlit run src/app.py")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lstm", action="store_true",
                         help="Also train the LSTM sequence-model baseline (requires torch).")
    args = parser.parse_args()
    main(include_lstm=args.lstm)
