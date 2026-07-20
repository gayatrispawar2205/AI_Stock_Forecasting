# Research Report: Does Financial News Sentiment Improve Next-Day Stock Price Forecasts?

**An empirical study combining technical indicators and NLP-derived news sentiment
for short-horizon equity price prediction**

*Status: template — fill in the bracketed `[ ]` numbers after running
`python src/run_pipeline.py` on real data, then delete this line.*

---

## Abstract

Predicting next-day stock closing prices is a canonical but difficult problem: equity
prices are close to informationally efficient, so any single feature typically explains
only a small fraction of next-day variance. This report investigates a narrower, more
tractable question: **conditional on a standard set of technical indicators, does
adding NLP-derived sentiment from financial news headlines produce a statistically
significant reduction in next-day closing-price forecast error?** We build an
end-to-end pipeline that merges historical OHLCV price data with sentiment scores
derived from financial news headlines (VADER lexicon-based scoring, with an optional
FinBERT transformer variant), engineer a standard technical-indicator feature set (SMA,
EMA, RSI, MACD, Bollinger Bands, ATR, OBV), and train three model families — Linear
Regression, Random Forest, and XGBoost, plus an optional LSTM sequence-model baseline
— under strict chronological (walk-forward) validation. We compare a "technical-only"
feature set against a "technical + sentiment" feature set for each model, and test the
difference in forecast accuracy using the Diebold-Mariano test (Diebold & Mariano,
1995) with the Harvey-Leybourne-Newbold small-sample correction, plus a Wilcoxon
signed-rank test as a distribution-free robustness check. For [TICKER], over the period
[START_DATE]–[END_DATE], sentiment features [produced / did not produce] a
statistically significant improvement (p = [X.XXXX]) in RMSE for the best-performing
model ([MODEL_NAME]), an RMSE change of [±X.XX%]. We discuss this result in the context
of the broader literature on textual sentiment and asset prices, and note the specific
limitations of headline-level, short-history news sentiment as a signal.

---

## 1. Introduction & Research Question

Retail-facing "stock predictor" projects commonly report a single accuracy number for
a single model trained on price history alone, with no discussion of whether the
result would survive a more careful evaluation, and no attempt to isolate *which*
inputs are actually responsible for the model's performance. This project instead
asks one precise, falsifiable question:

> **RQ:** Holding the model and the technical feature set fixed, does adding
> news-sentiment features produce a statistically significant reduction in next-day
> closing-price forecast error, relative to a technical-indicators-only baseline?

This framing matters for two reasons. First, it makes the sentiment signal's
contribution *isolable* — an ablation, not just a bundled feature. Second, it forces
an honest possible outcome: the null result ("sentiment did not help, at conventional
significance levels, for this ticker/period") is retained and reported rather than
discarded, which is itself standard practice in empirical research but is rarely done
in project-style stock-prediction work.

## 2. Related Work

Textual sentiment and social-media mood as predictors of asset prices is a
well-established sub-literature in behavioral finance and financial NLP:

- Bollen, Mao, and Zeng (2011) used Twitter mood indicators (via OpinionFinder and
  GPOMS) and reported that including specific public-mood dimensions improved
  same-day directional (up/down) prediction accuracy for the Dow Jones Industrial
  Average, though the paper's methodology and generalizability were later contested
  (Lachanski & Pav, 2017, *Econ Journal Watch*) — a useful reminder that headline
  positive results in this literature deserve independent statistical scrutiny, which
  is exactly what this project's Diebold-Mariano test is designed to provide rather
  than assume.
- Tetlock (2007, *Journal of Finance*) showed that media pessimism (measured from a
  Wall Street Journal column) predicted downward pressure on market prices and that
  the effect reverted, consistent with a temporary sentiment/liquidity effect rather
  than genuine new information.
- Araci (2019) introduced **FinBERT**, a BERT-based language model fine-tuned for
  financial sentiment classification, showing it outperforms general-purpose
  sentiment lexicons and generic transformer sentiment models on finance-domain text
  — the basis for this project's optional FinBERT scoring path
  (`sentiment_analysis.py`, `SENTIMENT_ENGINE="finbert"`).

This project sits closest in spirit to the technical-plus-sentiment forecasting
literature (e.g. combining engineered price features with headline/news sentiment for
short-horizon regression), but is explicit about two things much of that literature is
not always explicit about: (1) a strict walk-forward/chronological evaluation
protocol, and (2) a formal significance test on the *marginal* contribution of
sentiment, rather than reporting only the accuracy of the full (sentiment-included)
model in isolation.

## 3. Data

| | |
|---|---|
| **Ticker** | `[TICKER]` (default: AAPL) |
| **Price data source** | Yahoo Finance via `yfinance` |
| **Price date range** | `[START_DATE]` – `[END_DATE]` |
| **News data source** | NewsAPI (`everything` endpoint), query = company name |
| **News coverage window** | Last ~29 days (NewsAPI free-tier limitation) |
| **Sentiment engine** | VADER (default) or FinBERT (optional, `SENTIMENT_ENGINE=finbert`) |
| **Total engineered-feature rows** | `[N_ROWS]` (after indicator warm-up window is dropped) |
| **Train / test split** | Chronological, last 15% of days held out (`TEST_SIZE_RATIO=0.15`) |

**Known limitation, stated explicitly rather than glossed over:** because the free
NewsAPI tier only returns roughly the last month of articles, the sentiment features
for the majority of the multi-year price history are effectively "no news observed
that day" (filled as neutral / zero headline count), not "neutral sentiment
confirmed." This means the ablation study's statistical power to detect a sentiment
effect is concentrated in the most recent ~29 days of the dataset. This is disclosed
here — and in the dashboard — rather than hidden, and is the single most important
caveat when interpreting the significance test result in Section 5.

## 4. Methodology

### 4.1 Feature engineering
Technical indicators (`src/technical_indicators.py`): SMA (10/20/50), EMA (12/26), RSI
(14), MACD (12/26/9) with signal and histogram, Bollinger Bands (20, ±2σ), ATR (14),
OBV, daily return, lagged closes/returns (1/2/3/5 days), and 10-day realized
volatility. Sentiment features (`src/sentiment_analysis.py`,
`src/feature_engineering.py`): daily headline count, mean compound sentiment,
positive/negative/neutral headline counts, and 3-day / 7-day rolling sentiment
averages.

### 4.2 Models
- **Linear Regression** — interpretable baseline; assumes an approximately linear
  relationship between engineered features and next-day close.
- **Random Forest** (300 trees, max depth 8) — non-linear, robust to feature scale
  and irrelevant features, provides feature-importance diagnostics.
- **XGBoost** (400 rounds, max depth 4, learning rate 0.03) — gradient-boosted trees,
  typically the strongest tabular-data baseline in practice.
- **LSTM** (optional, `src/lstm_model.py`) — a single-layer LSTM over a 20-day
  sliding window of the same engineered feature set, included so the comparison is
  not limited to models that treat each day as an independent observation.

### 4.3 Validation protocol — why it is *not* a standard train/test split
Randomly shuffling rows before a train/test split (`shuffle=True`, the scikit-learn
default) would let the model train on days *after* the days it is tested on — direct
lookahead bias, and a common error in beginner time-series projects. This project
instead uses:

1. **`TimeSeriesSplit` cross-validation** (`src/train_model.py`,
   `cross_validate_model`) during model comparison: each fold trains only on data
   chronologically preceding its validation fold.
2. **A single chronological hold-out test set** — the final `TEST_SIZE_RATIO` (15%)
   of trading days — used once, for the headline metrics reported below, mirroring
   how the model would actually be used (train on the past, predict the unseen
   future).
3. **Feature scaling fit on the training partition only** (`StandardScaler`), applied
   to the test partition, to avoid leaking test-set distributional information into
   training.
4. **LSTM sequence windows constructed within each split only** — no sliding window is
   allowed to span the train/test boundary.

### 4.4 Statistical significance testing (`src/statistical_tests.py`,
`src/ablation_study.py`)
For each model family, two variants are trained on an identical chronological split:
`full_with_sentiment` (all engineered features) and `technical_only` (sentiment
columns removed). Their paired squared-error series on the held-out test set are
compared using:

- **Diebold-Mariano test** (Diebold & Mariano, 1995), with the Harvey, Leybourne &
  Newbold (1997) small-sample correction, since test sets of this size (tens to low
  hundreds of trading days) are well below the asymptotic regime the original DM test
  assumes.
- **Wilcoxon signed-rank test** as a non-parametric robustness check that does not
  assume the loss differential is normally distributed.

The null hypothesis in both cases: *the two feature sets produce forecasts with
statistically indistinguishable accuracy.*

## 5. Results

*Run `python src/run_pipeline.py` (optionally with `--lstm`), then
`python src/final_comparison.py`, and fill in this section from
`outputs/reports/[TICKER]_final_master_comparison.csv` and
`outputs/reports/[TICKER]_ablation_study.csv`.*

### 5.1 Overall model comparison (technical + sentiment features)

| Model | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| Linear Regression | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| Random Forest | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| XGBoost | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| LSTM (optional) | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

### 5.2 Ablation study: technical-only vs. technical + sentiment

| Model | Feature set | RMSE | Δ RMSE vs. technical-only | DM p-value | Wilcoxon p-value | Significant at α=0.05? |
|---|---|---|---|---|---|---|
| Random Forest | technical_only | `[ ]` | — | — | — | — |
| Random Forest | + sentiment | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[Y/N]` |
| XGBoost | technical_only | `[ ]` | — | — | — | — |
| XGBoost | + sentiment | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[Y/N]` |

### 5.3 Feature importance

*Insert `outputs/plots/[TICKER]_feature_importance_xgboost.png` and discuss which
features dominate — in most runs of this kind of pipeline, lagged price/return
features dominate over sentiment features in raw importance, which is itself an
informative (and defensible) result to report, not a failure of the pipeline.*

## 6. Discussion

*Write this after seeing real numbers. Prompts to address:*
- If sentiment was **not** significant: is this consistent with market efficiency
  (public news is priced in near-instantaneously) and/or with the ~29-day news
  coverage limitation reducing statistical power? Which is more likely here, and why?
- If sentiment **was** significant: is the effect size large enough to matter
  practically (e.g., relative to typical daily price volatility and to transaction
  costs), or statistically significant but practically small?
- How consistent is the result across Random Forest and XGBoost? Agreement across
  model families is stronger evidence than a result that only appears in one model.
- What does the feature-importance plot suggest about *why* the result came out the
  way it did?

## 7. Limitations

1. **Short sentiment history** — free-tier NewsAPI restricts sentiment coverage to
   roughly the last month, sharply limiting the number of independent sentiment
   observations available to any test.
2. **Single-ticker, single-period study** — results here are not necessarily
   representative of other tickers, sectors, or market regimes (e.g. high- vs.
   low-volatility periods); a stronger version of this study would repeat the
   ablation across multiple tickers.
3. **Headline-level sentiment only** — full article text, analyst reports, and
   earnings-call transcripts are not included; headline sentiment may be a noisier
   proxy for "true" information content than full-text analysis.
4. **Near-random-walk target** — next-day closing price is close to a random walk in
   efficient markets; even a "successful" model here should not be interpreted as
   evidence of exploitable market inefficiency, and none of this is intended as
   trading advice (see project README disclaimer).
5. **No transaction-cost or backtest evaluation** — statistical significance in
   forecast error does not imply a profitable trading strategy after costs, slippage,
   and risk-adjustment; this project deliberately stops at the forecasting question
   and does not claim otherwise.

## 8. Future Work

- Repeat the ablation across multiple tickers/sectors to test generalizability.
- Backfill historical sentiment via a paid/archival news source (e.g. GDELT, Refinitiv)
  to remove the 29-day coverage constraint and re-run the significance test with much
  greater statistical power.
- Compare VADER vs. FinBERT sentiment scoring heads-to-head on the same ablation
  design.
- Extend to multi-day-ahead forecasting and evaluate whether sentiment's marginal
  value changes with horizon.
- Add a simple backtested trading strategy (with transaction costs) purely as a
  robustness/sanity check, clearly separated from the forecasting research question.

## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language
  Models. *arXiv preprint arXiv:1908.10063*.
- Bollen, J., Mao, H., & Zeng, X. (2011). Twitter mood predicts the stock market.
  *Journal of Computational Science*, 2(1), 1-8.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of
  Business & Economic Statistics*, 13(3), 253-263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction
  mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
- Lachanski, M., & Pav, S. (2017). Shy of the Character Limit: "Twitter Mood Predicts
  the Stock Market" Revisited. *Econ Journal Watch*, 14(3), 302-345.
- Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in
  the stock market. *The Journal of Finance*, 62(3), 1139-1168.
