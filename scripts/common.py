"""
Shared utilities for the EDGAR investment signals pipeline.
"""

from pathlib import Path
from typing import List, Dict
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Path constants
CONFIG_DIR = Path("config")
DATA_DIR = Path("data")
EDGAR_DIR = DATA_DIR / "edgar"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
ANALYSIS_DIR = Path("analysis")

# Columns to exclude from features
EXCLUDE_COLS = [
    'ticker', 'company_name', 'cik', 'filing_date', 'report_date',
    'filing_year', 'split',
    'return_30d', 'return_90d', 'return_180d',
    'label_30d', 'label_90d', 'label_180d',
    'market_cap', 'trailing_pe', 'forward_pe', 'price_to_book'
]


def read_user_agent() -> str:
    """Read SEC-compliant User-Agent from config file."""
    ua_path = CONFIG_DIR / "user_agent.txt"
    if not ua_path.exists():
        raise SystemExit(f"Missing file: {ua_path.resolve()}")
    ua = ua_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(ua) < 10 or "@" not in ua:
        raise SystemExit("Please set a descriptive User-Agent with contact email in config/user_agent.txt")
    return ua


def read_tickers() -> List[str]:
    """Read stock tickers from config file."""
    tickers_path = CONFIG_DIR / "tickers.txt"
    if not tickers_path.exists():
        raise SystemExit(f"Missing file: {tickers_path.resolve()}")
    tickers = [t.strip().upper() for t in tickers_path.read_text(encoding="utf-8").splitlines() if t.strip()]
    if not tickers:
        raise SystemExit("config/tickers.txt is empty")
    return tickers


def get_feature_columns(df) -> List[str]:
    """Get list of feature columns (exclude metadata and target columns)."""
    return [c for c in df.columns if c not in EXCLUDE_COLS]


def evaluate_model(y_true, y_pred, y_pred_proba=None) -> Dict[str, float]:
    """Evaluate model performance with standard metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    if y_pred_proba is not None:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            metrics['auc'] = 0.0
    return metrics


def make_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(item) for item in obj]
    return obj


def ensure_dirs():
    """Create all required directories."""
    for d in [EDGAR_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR, ANALYSIS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

