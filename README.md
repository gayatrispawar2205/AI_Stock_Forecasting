# 📈 AI-Powered Stock News Sentiment & Stock Price Forecasting

An end-to-end machine learning system that predicts a stock's **next-day closing price**
by combining **technical analysis** of historical price data with **NLP-based sentiment
analysis** of real financial news headlines — served through an interactive **Streamlit
dashboard**.

Built as a graduate-portfolio project for MS Data Science / AI applications.

---

## Why this project

Most "stock predictor" student projects use price history alone, train one model, report
one accuracy number, and stop. This project is built around a specific, falsifiable
**research question** instead:

> **Does financial news sentiment provide a statistically significant improvement in
> next-day closing-price forecasts, beyond what technical indicators alone capture?**

That framing changes what had to be built: a proper walk-forward validation protocol (no
shuffling — a common time-series mistake), an **ablation study** that isolates the
sentiment signal from the technical-indicator signal, and a **Diebold-Mariano
significance test** (the standard econometrics test for comparing forecast accuracy) so
the answer is a defensible statistical claim, not an eyeballed RMSE comparison. The full
methodology and a fill-in-the-numbers results writeup are in
[`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md).

## Features

- 🔗 **Real data**: live OHLCV prices via [yfinance](https://github.com/ranaroussi/yfinance) and
  real financial headlines via [NewsAPI](https://newsapi.org)
- 🧮 **7 technical indicators**: SMA, EMA, RSI, MACD, Bollinger Bands, ATR, OBV
- 📰 **NLP sentiment scoring**: VADER (default, fast) or FinBERT (transformer, finance-tuned)
- 🗄️ **SQLite** persistence layer for prices, sentiment, and prediction history
- 🤖 **4 models compared**: Linear Regression, Random Forest, XGBoost, and an optional
  LSTM sequence-model baseline
- ⏱️ **Proper time-series validation**: `TimeSeriesSplit` cross-validation + a strict
  chronological hold-out test set (no shuffling, no lookahead bias)
- 🔬 **Ablation study + significance testing**: isolates the marginal contribution of
  sentiment features using a Diebold-Mariano test and a Wilcoxon signed-rank test —
  not just "model A had lower RMSE than model B"
- 📊 **Metrics**: MAE, RMSE, R², MAPE
- 📄 **Research report** (`docs/RESEARCH_REPORT.md`): abstract, related work with real
  citations, methodology, results template, limitations, future work
- 🖥️ **Interactive Streamlit dashboard**: candlestick charts, live prediction, sentiment
  timeline, feature importance

## Tech Stack

`Python` · `Pandas` · `NumPy` · `SQLite` · `yfinance` · `NewsAPI` · `NLTK (VADER)` / `FinBERT`
· `Scikit-learn` · `XGBoost` · `Matplotlib` · `Plotly` · `Streamlit` · `Joblib`

## Architecture

```
                ┌───────────────┐        ┌──────────────────┐
                │  yfinance API │        │    NewsAPI        │
                └───────┬───────┘        └─────────┬────────┘
                        │                            │
                        ▼                            ▼
                ┌───────────────┐        ┌──────────────────┐
                │ data_loader.py│        │  news_fetcher.py  │
                └───────┬───────┘        └─────────┬────────┘
                        │                            │
                        ▼                            ▼
                ┌───────────────┐        ┌──────────────────┐
                │  SQLite (raw)  │        │ sentiment_analysis│
                │  stock_prices  │        │  .py (VADER/      │
                └───────┬───────┘        │   FinBERT)         │
                        │                └─────────┬────────┘
                        │                            │
                        ▼                            ▼
                ┌────────────────────────────────────────────┐
                │           feature_engineering.py             │
                │  (technical indicators + sentiment merge +   │
                │        next-day close target)                │
                └───────────────────┬────────────────────────┘
                                     ▼
                ┌────────────────────────────────────────────┐
                │                train_model.py                 │
                │   TimeSeriesSplit CV + chronological test     │
                │   Linear Regression | Random Forest | XGBoost │
                └───────────────────┬────────────────────────┘
                                     ▼
                ┌───────────────┐        ┌──────────────────┐
                │evaluate_model.py│      │    predict.py      │
                └───────┬───────┘        └─────────┬────────┘
                        │                            │
                        └─────────────┬──────────────┘
                                       ▼
                              ┌───────────────┐
                              │    app.py       │
                              │  (Streamlit)    │
                              └───────────────┘
```

## Folder Structure

```
AI_Stock_Forecasting/
│
├── data/
│   ├── raw/               # Raw OHLCV CSVs from yfinance
│   ├── processed/          # Engineered features, daily sentiment
│   └── news/                # Raw + sentiment-scored news headlines
│
├── database/
│   └── stock.db             # SQLite database (prices, sentiment, predictions)
│
├── models/                  # Trained models (.joblib) + scaler + feature list
│
├── outputs/
│   ├── plots/                # Actual vs predicted, feature importance
│   ├── reports/               # Model comparison metrics (CSV)
│   └── predictions/           # Test-set prediction CSVs
│
├── src/
│   ├── config.py              # Central configuration (ticker, dates, paths, keys)
│   ├── data_loader.py         # Step 1: download & store stock prices
│   ├── database.py            # SQLite helper layer
│   ├── technical_indicators.py# SMA, EMA, RSI, MACD, Bollinger, ATR, OBV
│   ├── news_fetcher.py        # Step 2: download financial news
│   ├── sentiment_analysis.py  # Step 3: VADER/FinBERT sentiment scoring
│   ├── feature_engineering.py # Step 4: merge + build model-ready dataset
│   ├── train_model.py         # Step 5: train & validate Linear/RF/XGBoost
│   ├── evaluate_model.py      # Step 6: metrics table + diagnostic plots
│   ├── statistical_tests.py   # Diebold-Mariano + Wilcoxon significance tests
│   ├── ablation_study.py      # Step 7: sentiment vs. technical-only, tested for significance
│   ├── lstm_model.py          # Optional: LSTM sequence-model baseline (needs torch)
│   ├── predict.py             # Predict tomorrow's close
│   ├── final_comparison.py    # Aggregates all results into one master table
│   ├── run_pipeline.py        # Runs the full pipeline in one command
│   └── app.py                 # Streamlit dashboard
│
├── docs/
│   └── RESEARCH_REPORT.md     # Abstract, related work, methodology, results, discussion
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/AI_Stock_Forecasting.git
cd AI_Stock_Forecasting
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get a free NewsAPI key

Sign up at [newsapi.org](https://newsapi.org/register) (free tier, no credit card),
then set it as an environment variable — **never commit API keys to git**:

```bash
export NEWSAPI_KEY="your_key_here"       # Windows (PowerShell): $env:NEWSAPI_KEY="your_key_here"
```

> **Note:** NewsAPI's free tier only returns articles from the **last ~30 days**. This is
> a documented limitation of the free tier, not a bug — the pipeline handles missing older
> sentiment gracefully (filled as neutral) and this is called out explicitly in the
> dashboard.

### 3. (Optional) Change the stock ticker

Edit `TICKER` and `COMPANY_NAME` in `src/config.py`, or set an environment variable:

```bash
export STOCK_TICKER="MSFT"
```

### 4. Run the full pipeline

```bash
python src/run_pipeline.py
```

This runs, in order: download prices → fetch news → score sentiment → engineer features
→ train models → evaluate → **run the ablation study (sentiment significance test)** →
predict tomorrow's close → build the master comparison table. Each step can also be run
individually (see file list above) if you only want to refresh part of the pipeline.

To also train the LSTM sequence-model baseline (requires `torch`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/run_pipeline.py --lstm
```

**To reproduce the research report's results table**, after running the pipeline:

```bash
python src/final_comparison.py
```

then fill the numbers from `outputs/reports/<TICKER>_final_master_comparison.csv` and
`outputs/reports/<TICKER>_ablation_study.csv` into `docs/RESEARCH_REPORT.md`.

### 5. Launch the dashboard

```bash
streamlit run src/app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

## Methodology Notes (for interviews / SOP)

- **No shuffling.** Standard `train_test_split(..., shuffle=True)` leaks future
  information into training for time-series data. This project uses `TimeSeriesSplit`
  for cross-validation and a strict chronological hold-out (most recent ~15% of days)
  for final testing.
- **Scaler fit on train only.** `StandardScaler` is fit exclusively on the training
  partition and applied to the test partition — avoiding test-set leakage into
  feature scaling.
- **Sentiment as a genuinely new signal**, not a repackaged price feature — it's fetched
  independently from a news API and merged in by date, with missing-news days treated as
  neutral rather than dropped (avoids silently shrinking the training set).
- **Ablation study, not just a feature bundle.** Every model is trained twice — with and
  without sentiment features, on an identical split — so sentiment's contribution can be
  isolated rather than assumed.
- **Statistical significance, not eyeballed RMSE.** The difference between the two
  variants is tested with a Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample
  correction) and a Wilcoxon signed-rank test, so "model with sentiment did better" is
  either backed by a p-value or explicitly reported as a null result.
- **Multiple model families compared**, not just one — Linear Regression as an
  interpretable baseline, Random Forest and XGBoost as stronger non-linear learners, and
  an optional LSTM that can exploit temporal order directly — selected by test RMSE,
  with feature importance inspected for the winning tree-based model.

## Results

The full writeup — abstract, related work, methodology, discussion, limitations — is in
[`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md). Quick-reference outputs after
running the pipeline:

- `outputs/reports/<TICKER>_model_comparison.csv` — MAE / RMSE / R² / MAPE per model
- `outputs/reports/<TICKER>_ablation_study.csv` — sentiment vs. technical-only, with
  Diebold-Mariano and Wilcoxon p-values
- `outputs/reports/<TICKER>_final_master_comparison.csv` — everything combined, sorted
  by RMSE
- `outputs/plots/<TICKER>_actual_vs_predicted.png`
- `outputs/plots/<TICKER>_feature_importance_xgboost.png`

(Fill in your actual numbers here once you've run the pipeline — this is exactly the
"Results" + "Accuracy Table" section your GitHub README should show off.)

| Model              | Feature set | MAE | RMSE | R² | MAPE |
|---------------------|-------------|-----|------|----|------|
| Linear Regression   | + sentiment |     |      |    |      |
| Random Forest       | + sentiment |     |      |    |      |
| Random Forest       | technical-only |  |      |    |      |
| XGBoost             | + sentiment |     |      |    |      |
| XGBoost             | technical-only |  |      |    |      |
| LSTM (optional)     | + sentiment |     |      |    |      |

**Is sentiment's contribution statistically significant?** `[fill in from
outputs/reports/<TICKER>_ablation_study.csv — report the Diebold-Mariano p-value and
state the verdict explicitly, including if it's a null result]`

## Limitations & Future Scope

- Next-day closing price prediction is inherently noisy; stock prices are close to a
  random walk, and no model here is intended for real trading decisions.
- NewsAPI free tier limits historical sentiment depth to ~29 days — a paid/archival news
  source (e.g. Refinitiv, Bloomberg, GDELT) would allow multi-year sentiment backtesting
  and would substantially increase the statistical power of the ablation study.
- A single-layer LSTM baseline is included (`src/lstm_model.py`), but a
  Transformer-based sequence model is a natural next step.
- Remaining extensions: repeat the ablation across multiple tickers/sectors to test
  generalizability, multi-day-ahead forecasting, portfolio-level multi-ticker modeling,
  options-implied volatility as a feature, and a transaction-cost-aware backtest of a
  simple trading strategy against buy-and-hold (kept explicitly separate from the
  forecasting research question — see `docs/RESEARCH_REPORT.md` §7-8 for the full
  discussion).

## Disclaimer

This project is for educational and portfolio purposes only. It is **not financial
advice** and should not be used to make real investment decisions.

## License

MIT
