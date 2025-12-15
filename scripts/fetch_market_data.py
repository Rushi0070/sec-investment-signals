"""Fetch market data and calculate forward returns for investment signals."""

import argparse
import warnings
from datetime import timedelta
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf
from tqdm import tqdm
from common import FEATURES_DIR

warnings.filterwarnings('ignore')


def fetch_prices(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Fetch historical price data for a ticker."""
    try:
        df = yf.Ticker(ticker).history(start=start, end=end)
        if df.empty:
            return None
        df = df[['Close']].rename(columns={'Close': 'price'})
        df.index.name = 'date'
        df = df.reset_index()
        df['date'] = pd.to_datetime(df['date']).dt.date
        return df
    except Exception as e:
        print(f"[ERROR] {ticker}: {e}")
        return None


def calculate_returns(filing_date: str, prices: pd.DataFrame, horizons: List[int]) -> Dict[str, float]:
    """Calculate forward returns from filing date."""
    filing_date = pd.to_datetime(filing_date).date()
    prices = prices[prices['date'] >= filing_date].sort_values('date')
    
    if prices.empty:
        return {f'return_{h}d': None for h in horizons}
    
    base_price, base_date = prices.iloc[0]['price'], prices.iloc[0]['date']
    returns = {}
    
    for h in horizons:
        target = base_date + timedelta(days=h)
        future = prices[prices['date'] >= target]
        returns[f'return_{h}d'] = (future.iloc[0]['price'] - base_price) / base_price if not future.empty else None
    
    return returns


def main():
    parser = argparse.ArgumentParser(description="Fetch market data and calculate returns")
    parser.add_argument("--horizons", nargs="+", type=int, default=[30, 90, 180])
    parser.add_argument("--skip-fundamentals", action="store_true")
    args = parser.parse_args()
    
    nlp_path = FEATURES_DIR / "nlp_features.csv"
    if not nlp_path.exists():
        raise SystemExit("Missing nlp_features.csv. Run extract_features.py first.")
    
    df = pd.read_csv(nlp_path)
    print(f"[INFO] Loaded {len(df)} filings")
    
    tickers = df['ticker'].unique()
    min_date = pd.to_datetime(df['filing_date']).min() - timedelta(days=30)
    max_date = pd.to_datetime(df['filing_date']).max() + timedelta(days=max(args.horizons) + 30)
    
    print(f"[INFO] Fetching prices for {len(tickers)} tickers")
    prices = {t: fetch_prices(t, str(min_date.date()), str(max_date.date())) 
              for t in tqdm(tickers, desc="Fetching")}
    prices = {k: v for k, v in prices.items() if v is not None}
    
    # Calculate returns
    market_data = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Calculating"):
        record = {'ticker': row['ticker'], 'filing_date': row['filing_date']}
        if row['ticker'] in prices:
            record.update(calculate_returns(row['filing_date'], prices[row['ticker']], args.horizons))
        else:
            record.update({f'return_{h}d': None for h in args.horizons})
        market_data.append(record)
    
    market_df = pd.DataFrame(market_data)
    merged = df.merge(market_df, on=['ticker', 'filing_date'], how='left')
    
    # Add binary labels
    for h in args.horizons:
        col = f'return_{h}d'
        if col in merged.columns:
            median = merged[col].median()
            merged[f'label_{h}d'] = (merged[col] > median).astype(int)
            print(f"[INFO] Median {h}d return: {median:.4f}")
    
    # Train/val/test split
    merged['filing_year'] = pd.to_datetime(merged['filing_date']).dt.year
    merged['split'] = 'train'
    merged.loc[merged['filing_year'] == 2023, 'split'] = 'val'
    merged.loc[merged['filing_year'] >= 2024, 'split'] = 'test'
    
    merged.to_csv(FEATURES_DIR / "master_dataset.csv", index=False)
    print(f"\n[COMPLETE] Saved master_dataset.csv with {len(merged)} samples")
    print(merged['split'].value_counts().sort_index())


if __name__ == "__main__":
    main()
