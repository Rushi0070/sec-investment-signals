# SEC 10-K Investment Signal Extraction

A machine learning pipeline that extracts investment signals from SEC 10-K filings using NLP and predicts stock returns.

## Overview

This project analyzes the language in SEC 10-K annual reports to predict future stock performance. It uses FinBERT for financial sentiment analysis combined with linguistic features to achieve **76.92% accuracy** in predicting whether stocks will outperform.

### Key Results

| Metric | Value |
|--------|-------|
| Best Model | CatBoost |
| Test Accuracy | 76.92% |
| Test AUC | 0.810 |
| Best Strategy Return | 79.48% |
| Sharpe Ratio | 1.90 |
| Win Rate | 80% |

## Features

- **Data Collection**: Automated SEC EDGAR API integration for 10-K filings
- **Text Extraction**: HTML parsing and section segmentation (MD&A, Risk Factors, Business)
- **NLP Features**: 32 features including FinBERT sentiment, readability metrics, and keyword densities
- **ML Models**: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Neural Network
- **Interpretability**: SHAP explanations for model predictions
- **Backtesting**: Trading strategy simulation with transaction costs

## Project Structure

```
.
├── scripts/                    # Pipeline scripts
│   ├── common.py              # Shared utilities
│   ├── build_cik_map.py       # Map tickers to SEC CIK
│   ├── fetch_filings_metadata.py
│   ├── extract_text.py        # Parse 10-K HTML
│   ├── extract_features.py    # NLP feature extraction
│   ├── fetch_market_data.py   # Stock prices and returns
│   ├── train_baseline.py      # Baseline models
│   ├── train_advanced_models.py
│   ├── explain_models.py      # SHAP analysis
│   ├── backtest_strategy.py   # Trading simulation
│   └── create_final_deliverables.py
├── config/                     # Configuration
│   ├── tickers.txt            # Stock tickers to analyze
│   └── user_agent.txt         # SEC API user agent
├── data/                       # Data (generated)
├── models/                     # Trained models (generated)
├── results/                    # Metrics and reports (generated)
└── analysis/                   # Visualizations (generated)
```

## Installation

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager

### Setup

```bash
git clone https://github.com/YOUR_USERNAME/sec-investment-signals.git
cd sec-investment-signals

# Install dependencies
uv sync

# Configure SEC API (required)
echo "YourName (your.email@example.com)" > config/user_agent.txt
```

## Usage

Run the complete pipeline:

```bash
# 1. Data Collection
uv run python scripts/build_cik_map.py
uv run python scripts/fetch_filings_metadata.py
uv run python scripts/extract_text.py

# 2. Feature Engineering
uv run python scripts/extract_features.py
uv run python scripts/fetch_market_data.py --skip-fundamentals

# 3. Model Training
uv run python scripts/train_baseline.py
uv run python scripts/train_advanced_models.py

# 4. Analysis
uv run python scripts/explain_models.py --model catboost
uv run python scripts/backtest_strategy.py --model catboost

# 5. Generate Reports
uv run python scripts/create_final_deliverables.py
```

## Methodology

### Data

- **Source**: SEC EDGAR database
- **Filings**: 39 10-K reports from 8 companies
- **Companies**: AAPL, MSFT, AMZN, GOOGL, META, NVDA, JPM, XOM
- **Period**: 2018-2025

### Feature Engineering

**Sentiment Features (FinBERT)**
- Mean sentiment score
- Sentiment standard deviation (volatility)
- Positive/negative/neutral ratios

**Linguistic Features**
- Text length, word count, sentence count
- Average words per sentence, average word length
- Keyword densities: uncertainty, risk, forward-looking

**Readability Metrics**
- Flesch Reading Ease
- Flesch-Kincaid Grade Level
- Fog Index

### Models

| Model | Test Accuracy | Test AUC |
|-------|--------------|----------|
| CatBoost | 76.92% | 0.810 |
| Neural Network | 69.23% | 0.691 |
| XGBoost | 61.54% | 0.631 |
| LightGBM | 53.85% | 0.500 |
| Logistic Regression | 53.85% | 0.476 |

### Trading Strategies

| Strategy | Return | Sharpe | Win Rate |
|----------|--------|--------|----------|
| Threshold >55% | 79.48% | 1.90 | 80% |
| Long-Only (Top 3) | 6.31% | 0.36 | 58% |
| Benchmark | 8.91% | 0.41 | - |

## Key Findings

1. **Risk Factors section is most predictive** - Top features come from Item 1A
2. **Sentiment volatility matters more than average sentiment** - `risk_sentiment_std` is the top feature
3. **Selective trading outperforms** - Trading only high-confidence predictions yields better results

## Technical Stack

- **NLP**: transformers (FinBERT), NLTK
- **ML**: scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch
- **Data**: pandas, yfinance, BeautifulSoup
- **Interpretability**: SHAP
- **Visualization**: matplotlib

## Limitations

- Small sample size (39 filings) - results need validation on larger dataset
- Limited to 8 large-cap stocks
- Time period 2018-2025 may not generalize to other market conditions

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [FinBERT](https://github.com/ProsusAI/finBERT) for financial sentiment analysis
- SEC EDGAR for public filing data
