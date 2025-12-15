"""Backtest investment strategies based on ML model predictions."""

import argparse
import json
import pickle
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from common import FEATURES_DIR, MODELS_DIR, RESULTS_DIR, ANALYSIS_DIR, get_feature_columns, make_serializable

warnings.filterwarnings('ignore')
BACKTEST_DIR = ANALYSIS_DIR / "backtest_plots"
BACKTEST_DIR.mkdir(parents=True, exist_ok=True)


def load_predictions(horizon: int, model_name: str) -> pd.DataFrame:
    """Load model and generate predictions."""
    df = pd.read_csv(FEATURES_DIR / "master_dataset.csv")
    df = df[df[f'return_{horizon}d'].notna()].copy()
    
    feature_cols = get_feature_columns(df)
    
    scaler = StandardScaler()
    train_mask = df['split'] == 'train'
    scaler.fit(df.loc[train_mask, feature_cols].values)
    X_scaled = scaler.transform(df[feature_cols].values)
    
    with open(MODELS_DIR / f"{model_name}_{horizon}d.pkl", 'rb') as f:
        model = pickle.load(f)
    
    df['prediction'] = model.predict(X_scaled)
    df['prediction_proba'] = model.predict_proba(X_scaled)[:, 1]
    df['actual_return'] = df[f'return_{horizon}d']
    
    return df


def backtest_long_only(df: pd.DataFrame, top_n: int, tx_cost: float = 0.001) -> Dict:
    """Backtest long-only strategy: buy top N predicted stocks."""
    returns, dates, holdings = [], [], []
    
    for date in sorted(df['filing_date'].unique()):
        date_df = df[df['filing_date'] == date].sort_values('prediction_proba', ascending=False)
        selected = date_df.head(min(top_n, len(date_df)))
        
        if len(selected) > 0:
            net_return = selected['actual_return'].mean() - (2 * tx_cost)
            returns.append(net_return)
            dates.append(date)
            holdings.append(list(selected['ticker'].values))
    
    if not returns:
        return {'strategy': 'long_only', 'n_trades': 0, 'total_return': 0}
    
    cum_returns = np.cumprod(1 + np.array(returns))
    return {
        'strategy': 'long_only', 'top_n': top_n, 'n_trades': len(returns),
        'total_return': float(cum_returns[-1] - 1),
        'avg_return': float(np.mean(returns)),
        'sharpe_ratio': float(np.mean(returns) / np.std(returns) * np.sqrt(len(returns))) if np.std(returns) > 0 else 0,
        'max_drawdown': float((cum_returns / np.maximum.accumulate(cum_returns) - 1).min()),
        'win_rate': float((np.array(returns) > 0).mean()),
        'cumulative_returns': cum_returns.tolist()
    }


def backtest_threshold(df: pd.DataFrame, threshold: float, tx_cost: float = 0.001) -> Dict:
    """Backtest threshold strategy: only trade high-confidence predictions."""
    high_conf = df[df['prediction_proba'] >= threshold]
    if len(high_conf) == 0:
        return {'strategy': 'threshold', 'threshold': threshold, 'n_trades': 0, 'total_return': 0}
    
    returns, dates = [], []
    for date in sorted(high_conf['filing_date'].unique()):
        date_df = high_conf[high_conf['filing_date'] == date]
        if len(date_df) > 0:
            returns.append(date_df['actual_return'].mean() - (2 * tx_cost))
            dates.append(date)
    
    if not returns:
        return {'strategy': 'threshold', 'threshold': threshold, 'n_trades': 0, 'total_return': 0}
    
    cum_returns = np.cumprod(1 + np.array(returns))
    return {
        'strategy': 'threshold', 'threshold': threshold, 'n_trades': len(returns),
        'total_return': float(cum_returns[-1] - 1),
        'avg_return': float(np.mean(returns)),
        'sharpe_ratio': float(np.mean(returns) / np.std(returns) * np.sqrt(len(returns))) if np.std(returns) > 0 else 0,
        'win_rate': float((np.array(returns) > 0).mean()),
        'cumulative_returns': cum_returns.tolist()
    }


def calculate_benchmark(df: pd.DataFrame) -> Dict:
    """Calculate equal-weight benchmark returns."""
    returns = [df[df['filing_date'] == d]['actual_return'].mean() 
               for d in sorted(df['filing_date'].unique())]
    returns = [r for r in returns if not np.isnan(r)]
    
    cum_returns = np.cumprod(1 + np.array(returns))
    return {
        'strategy': 'benchmark',
        'total_return': float(cum_returns[-1] - 1),
        'avg_return': float(np.mean(returns)),
        'sharpe_ratio': float(np.mean(returns) / np.std(returns) * np.sqrt(len(returns))) if np.std(returns) > 0 else 0,
        'cumulative_returns': cum_returns.tolist()
    }


def plot_results(results_list: List[Dict], output_file):
    """Plot cumulative returns for all strategies."""
    plt.figure(figsize=(12, 6))
    
    for r in results_list:
        if 'cumulative_returns' in r and r.get('n_trades', 1) > 0:
            label = r['strategy']
            if 'top_n' in r:
                label += f" (top {r['top_n']})"
            elif 'threshold' in r:
                label += f" (>{r['threshold']:.0%})"
            plt.plot(r['cumulative_returns'], marker='o', label=label, linewidth=2)
    
    plt.xlabel('Rebalancing Period')
    plt.ylabel('Cumulative Return')
    plt.title('Strategy Backtest: Cumulative Returns')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Backtest investment strategies")
    parser.add_argument("--horizon", type=int, default=90, choices=[30, 90, 180])
    parser.add_argument("--model", type=str, default="catboost", choices=["xgboost", "lightgbm", "catboost"])
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    args = parser.parse_args()
    
    print("=" * 50)
    print(f"STRATEGY BACKTESTING ({args.model}, {args.horizon}d)")
    print("=" * 50)
    
    df = load_predictions(args.horizon, args.model)
    test_df = df[df['split'] == 'test'].copy()
    print(f"[INFO] Test samples: {len(test_df)}, Dates: {len(test_df['filing_date'].unique())}")
    
    all_results = [calculate_benchmark(test_df)]
    print(f"\n[Benchmark] Return: {all_results[0]['total_return']:.2%}, Sharpe: {all_results[0]['sharpe_ratio']:.4f}")
    
    for n in [2, 3, 5]:
        r = backtest_long_only(test_df, n, args.transaction_cost)
        all_results.append(r)
        if r['n_trades'] > 0:
            print(f"[Long Top {n}] Return: {r['total_return']:.2%}, Sharpe: {r['sharpe_ratio']:.4f}, Win: {r['win_rate']:.2%}")
    
    for t in [0.55, 0.60, 0.65]:
        r = backtest_threshold(test_df, t, args.transaction_cost)
        all_results.append(r)
        if r['n_trades'] > 0:
            print(f"[Threshold {t:.0%}] Return: {r['total_return']:.2%}, Sharpe: {r['sharpe_ratio']:.4f}, Win: {r['win_rate']:.2%}")
    
    plot_results(all_results, BACKTEST_DIR / f"backtest_comparison_{args.model}_{args.horizon}d.png")
    
    with open(RESULTS_DIR / f"backtest_results_{args.model}_{args.horizon}d.json", 'w') as f:
        json.dump(make_serializable(all_results), f, indent=2)
    
    print(f"\n[COMPLETE] Results saved to results/backtest_results_{args.model}_{args.horizon}d.json")


if __name__ == "__main__":
    main()
