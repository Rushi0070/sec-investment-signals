"""Train advanced ML models: XGBoost, LightGBM, CatBoost, Neural Network."""

import argparse
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from common import FEATURES_DIR, RESULTS_DIR, MODELS_DIR, get_feature_columns, evaluate_model, make_serializable

warnings.filterwarnings('ignore')
MODELS_DIR.mkdir(parents=True, exist_ok=True)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class SimpleNN(nn.Module):
    """Simple feedforward neural network."""
    def __init__(self, input_dim, hidden=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )
    
    def forward(self, x):
        return self.net(x)


def load_data(horizon: int):
    """Load and prepare data."""
    df = pd.read_csv(FEATURES_DIR / "master_dataset.csv")
    df = df[df[f'return_{horizon}d'].notna()].copy()
    
    feature_cols = get_feature_columns(df)
    label_col = f'label_{horizon}d'
    
    train, val, test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].values)
    X_val = scaler.transform(val[feature_cols].values)
    X_test = scaler.transform(test[feature_cols].values)
    
    return X_train, train[label_col].values, X_val, val[label_col].values, X_test, test[label_col].values, feature_cols


def train_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test):
    """Train and evaluate a model."""
    print(f"\n[{name}]")
    
    if name == 'xgboost':
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif name == 'lightgbm':
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(20, verbose=False)])
    elif name == 'catboost':
        model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
    
    results = {}
    for split, X, y in [('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)]:
        metrics = evaluate_model(y, model.predict(X), model.predict_proba(X)[:, 1])
        results[split] = metrics
        print(f"  {split.capitalize():5s} - Acc: {metrics['accuracy']:.4f}, AUC: {metrics.get('auc', 0):.4f}")
    
    return model, results


def train_neural_network(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train neural network."""
    if not TORCH_AVAILABLE:
        print("\n[Neural Network] Skipped (PyTorch not available)")
        return None, None
    
    print("\n[Neural Network]")
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).reshape(-1, 1)
    X_test_t = torch.FloatTensor(X_test)
    
    model = SimpleNN(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_train) - y_train.sum()) / y_train.sum()]))
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=8, shuffle=True)
    best_loss, patience, best_state = float('inf'), 0, None
    
    for _ in range(200):
        model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            criterion(model(batch_X), batch_y).backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        
        if val_loss < best_loss:
            best_loss, patience, best_state = val_loss, 0, model.state_dict().copy()
        else:
            patience += 1
            if patience >= 30:
                break
    
    model.load_state_dict(best_state)
    model.eval()
    
    results = {}
    with torch.no_grad():
        for split, X_t, y in [('train', X_train_t, y_train), ('val', X_val_t, y_val), ('test', X_test_t, y_test)]:
            proba = torch.sigmoid(model(X_t)).numpy().flatten()
            metrics = evaluate_model(y, (proba > 0.5).astype(int), proba)
            results[split] = metrics
            print(f"  {split.capitalize():5s} - Acc: {metrics['accuracy']:.4f}, AUC: {metrics.get('auc', 0):.4f}")
    
    return model, results


def main():
    parser = argparse.ArgumentParser(description="Train advanced ML models")
    parser.add_argument("--horizon", type=int, default=90, choices=[30, 90, 180])
    parser.add_argument("--models", nargs="+", choices=["xgboost", "lightgbm", "catboost", "nn", "all"], default=["all"])
    args = parser.parse_args()
    
    if "all" in args.models:
        args.models = ["xgboost", "lightgbm", "catboost", "nn"]
    
    print("=" * 50)
    print(f"ADVANCED MODEL TRAINING ({args.horizon}d horizon)")
    print("=" * 50)
    
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = load_data(args.horizon)
    print(f"[INFO] Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}, Features: {len(feature_cols)}")
    
    scale = (len(y_train) - y_train.sum()) / y_train.sum()
    models_config = {
        'xgboost': xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, scale_pos_weight=scale, random_state=42),
        'lightgbm': lgb.LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, class_weight='balanced', random_state=42, verbose=-1),
        'catboost': CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1, auto_class_weights='Balanced', random_state=42, verbose=False),
    }
    
    all_results, trained = {}, {}
    
    for name in args.models:
        if name == 'nn':
            model, results = train_neural_network(X_train, y_train, X_val, y_val, X_test, y_test)
            if results:
                all_results['neural_network'], trained['neural_network'] = results, model
        elif name in models_config:
            model, results = train_model(name, models_config[name], X_train, y_train, X_val, y_val, X_test, y_test)
            all_results[name], trained[name] = results, model
    
    # Save results and models
    with open(RESULTS_DIR / f"advanced_metrics_{args.horizon}d.json", 'w') as f:
        json.dump(make_serializable(all_results), f, indent=2)
    
    for name, model in trained.items():
        if name == 'neural_network' and TORCH_AVAILABLE:
            torch.save(model.state_dict(), MODELS_DIR / f"{name}_{args.horizon}d.pth")
        else:
            with open(MODELS_DIR / f"{name}_{args.horizon}d.pkl", 'wb') as f:
                pickle.dump(model, f)
        print(f"[SAVED] models/{name}_{args.horizon}d.*")
    
    print(f"\n[COMPLETE] Results saved to results/advanced_metrics_{args.horizon}d.json")


if __name__ == "__main__":
    main()
