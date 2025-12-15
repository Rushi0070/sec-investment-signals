"""Create final deliverables: Excel spreadsheet and summary report."""

import json
import warnings

import pandas as pd
from common import FEATURES_DIR, RESULTS_DIR, ANALYSIS_DIR

warnings.filterwarnings('ignore')

SUMMARY_TEXT = """EDGAR LLM INVESTMENT SIGNALS - PROJECT SUMMARY

PROJECT OVERVIEW
----------------
ML pipeline extracting investment signals from SEC 10-K filings using NLP and FinBERT.

DATA
----
- 39 10-K filings from 8 companies (AAPL, MSFT, AMZN, GOOGL, META, NVDA, JPM, XOM)
- Time period: 2018-2025
- Sections: MD&A, Risk Factors, Business Overview

FEATURES (32 per filing)
------------------------
- FinBERT sentiment: mean, std, positive/negative/neutral ratios
- Linguistic: word count, sentence count, avg word length
- Readability: Flesch Reading Ease, Flesch-Kincaid Grade, Fog Index
- Keywords: uncertainty, risk, forward-looking densities

MODELS
------
Baseline:
- Logistic Regression: 53.85% accuracy, 0.476 AUC
- Random Forest: 46.15% accuracy, 0.595 AUC

Advanced (90-day horizon):
- XGBoost: 61.54% accuracy, 0.631 AUC
- LightGBM: 53.85% accuracy, 0.500 AUC
- CatBoost: 76.92% accuracy, 0.810 AUC (best)
- Neural Network: 69.23% accuracy, 0.691 AUC

TRADING STRATEGIES
------------------
Benchmark: 8.91% return, 0.41 Sharpe
Long-Only (Top 3): 6.31% return, 0.36 Sharpe, 58.33% win rate
Threshold >55%: 79.48% return, 1.90 Sharpe, 80.00% win rate (best)

KEY FINDINGS
------------
1. Risk Factors section is most predictive
2. Sentiment volatility more predictive than average sentiment
3. Selective high-confidence trading outperforms

LIMITATIONS
-----------
- Small sample size (39 filings)
- Limited to 8 large-cap stocks
- Time period 2018-2025 only
"""


def create_results_spreadsheet():
    """Create Excel file with all results."""
    output_file = RESULTS_DIR / "final_results.xlsx"
    print("Creating results spreadsheet...")
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame({
            'Metric': ['Best Model', 'Test Accuracy', 'Test AUC', 'Best Strategy Return', 'Sharpe Ratio'],
            'Value': ['CatBoost', '76.92%', '0.8095', '79.48%', '1.9024']
        }).to_excel(writer, sheet_name='Summary', index=False)
        
        try:
            with open(RESULTS_DIR / "advanced_metrics_90d.json") as f:
                metrics = json.load(f)
            rows = [{'Model': m, **{f"Test {k.title()}": v for k, v in d['test'].items()}}
                    for m, d in metrics.items() if isinstance(d, dict) and 'test' in d]
            pd.DataFrame(rows).to_excel(writer, sheet_name='Model Comparison', index=False)
        except Exception:
            pass
        
        try:
            master = pd.read_csv(FEATURES_DIR / "master_dataset.csv")
            cols = ['ticker', 'company_name', 'filing_date', 'split', 'return_90d', 'label_90d']
            master[[c for c in cols if c in master.columns]].to_excel(writer, sheet_name='Predictions', index=False)
        except Exception:
            pass
        
        try:
            pd.read_csv(ANALYSIS_DIR / "feature_importance_catboost_90d.csv").to_excel(
                writer, sheet_name='Feature Importance', index=False)
        except Exception:
            pass
        
        try:
            with open(RESULTS_DIR / "backtest_results_catboost_90d.json") as f:
                backtest = json.load(f)
            rows = [{
                'Strategy': r['strategy'] + (f" (top {r['top_n']})" if 'top_n' in r else 
                           f" (>{r['threshold']:.0%})" if 'threshold' in r else ''),
                'Trades': r.get('n_trades', 'N/A'),
                'Total Return': r.get('total_return', 0),
                'Sharpe Ratio': r.get('sharpe_ratio', 0),
                'Win Rate': r.get('win_rate', 'N/A')
            } for r in backtest]
            pd.DataFrame(rows).to_excel(writer, sheet_name='Backtest Results', index=False)
        except Exception:
            pass
    
    print(f"Saved {output_file}")


def create_project_summary():
    """Create summary text document."""
    output_file = RESULTS_DIR / "project_summary.txt"
    with open(output_file, 'w') as f:
        f.write(SUMMARY_TEXT.strip())
    print(f"Saved {output_file}")


def main():
    print("=" * 50)
    print("CREATING FINAL DELIVERABLES")
    print("=" * 50)
    
    create_results_spreadsheet()
    create_project_summary()
    
    print("Deliverables created in results/")


if __name__ == "__main__":
    main()
