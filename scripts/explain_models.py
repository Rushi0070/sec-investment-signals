"""Model interpretability: SHAP explanations and feature importance."""

import argparse
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import StandardScaler
from common import FEATURES_DIR, MODELS_DIR, ANALYSIS_DIR, get_feature_columns, make_serializable

warnings.filterwarnings('ignore')
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def load_data_and_model(horizon: int, model_name: str):
    """Load dataset and trained model."""
    df = pd.read_csv(FEATURES_DIR / "master_dataset.csv")
    df = df[df[f'return_{horizon}d'].notna()].copy()
    
    feature_cols = get_feature_columns(df)
    label_col = f'label_{horizon}d'
    
    train = df[df['split'] == 'train']
    test = df[df['split'] == 'test']
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].values)
    X_test = scaler.transform(test[feature_cols].values)
    y_test = test[label_col].values
    
    with open(MODELS_DIR / f"{model_name}_{horizon}d.pkl", 'rb') as f:
        model = pickle.load(f)
    
    return model, X_train, X_test, y_test, feature_cols, test


def generate_feature_importance(model, X_test, feature_cols, model_name, horizon):
    """Generate and save feature importance."""
    print("[Feature Importance]")
    
    importance = model.feature_importances_ if hasattr(model, 'feature_importances_') else np.zeros(len(feature_cols))
    
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    importance_df.to_csv(ANALYSIS_DIR / f"feature_importance_{model_name}_{horizon}d.csv", index=False)
    
    plt.figure(figsize=(10, 8))
    top = importance_df.head(15)
    plt.barh(range(len(top)), top['importance'])
    plt.yticks(range(len(top)), top['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top 15 Features - {model_name}')
    plt.tight_layout()
    plt.savefig(ANALYSIS_DIR / f"feature_importance_{model_name}_{horizon}d.png", dpi=150)
    plt.close()
    
    print(f"  Top 5: {', '.join(importance_df.head(5)['feature'].tolist())}")
    return importance_df


def generate_shap_analysis(model, X_train, X_test, feature_cols, model_name, horizon):
    """Generate SHAP explanations."""
    print("[SHAP Analysis]")
    
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, feature_names=feature_cols, show=False)
        plt.savefig(ANALYSIS_DIR / f"shap_summary_{model_name}_{horizon}d.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("  Saved SHAP summary plot")
        return True
    except Exception as e:
        print(f"  SHAP failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate model interpretability analysis")
    parser.add_argument("--horizon", type=int, default=90, choices=[30, 90, 180])
    parser.add_argument("--model", type=str, default="catboost", choices=["xgboost", "lightgbm", "catboost"])
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()
    
    print("=" * 50)
    print(f"MODEL INTERPRETABILITY ({args.model}, {args.horizon}d)")
    print("=" * 50)
    
    model, X_train, X_test, y_test, feature_cols, test_df = load_data_and_model(args.horizon, args.model)
    print(f"Test samples: {len(X_test)}, Features: {len(feature_cols)}")
    
    importance_df = generate_feature_importance(model, X_test, feature_cols, args.model, args.horizon)
    
    if not args.skip_shap:
        generate_shap_analysis(model, X_train, X_test, feature_cols, args.model, args.horizon)
    
    summary = {
        'model': args.model,
        'horizon': args.horizon,
        'n_features': len(feature_cols),
        'n_test_samples': len(X_test),
        'test_accuracy': float((model.predict(X_test) == y_test).mean()),
        'top_10_features': importance_df.head(10).to_dict('records'),
    }
    
    with open(ANALYSIS_DIR / f"interpretability_summary_{args.model}_{args.horizon}d.json", 'w') as f:
        json.dump(make_serializable(summary), f, indent=2)
    
    print(f"Analysis saved to analysis/")


if __name__ == "__main__":
    main()
