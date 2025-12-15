"""Train baseline ML models for investment signal prediction."""

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from common import FEATURES_DIR, RESULTS_DIR, get_feature_columns, evaluate_model, make_serializable

warnings.filterwarnings('ignore')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(horizon: int):
    """Load and prepare data with train/val/test splits."""
    df = pd.read_csv(FEATURES_DIR / "master_dataset.csv")
    df = df[df[f'return_{horizon}d'].notna()].copy()
    
    feature_cols = get_feature_columns(df)
    label_col = f'label_{horizon}d'
    
    train = df[df['split'] == 'train']
    val = df[df['split'] == 'val']
    test = df[df['split'] == 'test']
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].values)
    X_val = scaler.transform(val[feature_cols].values)
    X_test = scaler.transform(test[feature_cols].values)
    
    return (X_train, train[label_col].values, 
            X_val, val[label_col].values,
            X_test, test[label_col].values, feature_cols)


def main():
    parser = argparse.ArgumentParser(description="Train baseline models")
    parser.add_argument("--horizon", type=int, default=90, choices=[30, 90, 180])
    args = parser.parse_args()
    
    print("=" * 50)
    print(f"BASELINE MODEL TRAINING ({args.horizon}d horizon)")
    print("=" * 50)
    
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = load_data(args.horizon)
    print(f"[INFO] Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    print(f"[INFO] Features: {len(feature_cols)}")
    
    results = {}
    
    # Naive baseline
    majority = int(y_train.mean() > 0.5)
    results['naive'] = {'test_accuracy': float((np.full_like(y_test, majority) == y_test).mean())}
    print(f"\n[Naive] Test Acc: {results['naive']['test_accuracy']:.4f}")
    
    # Logistic Regression
    lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    lr.fit(X_train, y_train)
    lr_metrics = {f'{s}_' + k: v for s, X, y in [('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)]
                  for k, v in evaluate_model(y, lr.predict(X), lr.predict_proba(X)[:, 1]).items()}
    results['logistic_regression'] = lr_metrics
    print(f"[LR] Test Acc: {lr_metrics['test_accuracy']:.4f}, AUC: {lr_metrics['test_auc']:.4f}")
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    rf_metrics = {f'{s}_' + k: v for s, X, y in [('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)]
                  for k, v in evaluate_model(y, rf.predict(X), rf.predict_proba(X)[:, 1]).items()}
    results['random_forest'] = rf_metrics
    print(f"[RF] Test Acc: {rf_metrics['test_accuracy']:.4f}, AUC: {rf_metrics['test_auc']:.4f}")
    
    # Save results
    with open(RESULTS_DIR / f"baseline_metrics_{args.horizon}d.json", 'w') as f:
        json.dump(make_serializable(results), f, indent=2)
    
    print(f"\n[COMPLETE] Results saved to results/baseline_metrics_{args.horizon}d.json")


if __name__ == "__main__":
    main()
