import pandas as pd
from sklearn.metrics import roc_auc_score

from V2 import get_v2_splits, tune_model_cv
from model import MODEL_CONFIGS

BLEND_WEIGHTS = {
    "CatBoost": 0.45,
    "LightGBM": 0.35,
    "XGBoost": 0.20,
}


def compute_blend_probability(catboost_prob, lightgbm_prob, xgboost_prob):
    """Compute weighted probability blend for CatBoost, LightGBM, and XGBoost."""
    return 0.45 * catboost_prob + 0.35 * lightgbm_prob + 0.20 * xgboost_prob


def run_v3(model_configs=None, n_splits=5):
    """Train CatBoost, XGBoost, and LightGBM on V2 splits and evaluate blended ROC AUC."""
    if model_configs is None:
        model_configs = {name: MODEL_CONFIGS[name] for name in BLEND_WEIGHTS}

    train_df, test_df, X_train, y_train, X_test, y_test, _, _ = get_v2_splits()

    print("V3 Using V2 80/20 Split Shapes:")
    print(f"  train_df: {train_df.shape} | X_train: {X_train.shape}")
    print(f"  test_df : {test_df.shape}  | X_test : {X_test.shape}")

    model_probs = {}
    results = []

    for name, config in model_configs.items():
        print(f"\nTraining & Tuning {name} ({n_splits}-Fold Stratified CV)...")
        best_params, cv_auc, test_probs = tune_model_cv(
            config["model_cls"],
            config["fixed_params"],
            config["param_grid"],
            X_train,
            y_train,
            X_test,
            n_splits=n_splits,
        )
        test_auc = roc_auc_score(y_test, test_probs)
        print(
            f"{name} | Best Params: {best_params} | "
            f"{n_splits}-Fold CV ROC AUC: {cv_auc:.4f} | Test ROC AUC: {test_auc:.4f}"
        )

        model_probs[name] = test_probs
        results.append(
            {
                "model": name,
                "cv_roc_auc": cv_auc,
                "test_roc_auc": test_auc,
                "best_params": best_params,
            }
        )

    blend_prob = compute_blend_probability(
        catboost_prob=model_probs["CatBoost"],
        lightgbm_prob=model_probs["LightGBM"],
        xgboost_prob=model_probs["XGBoost"],
    )
    final_blend_auc = roc_auc_score(y_test, blend_prob)

    results.append(
        {
            "model": "Blend (0.45*CatBoost + 0.35*LightGBM + 0.20*XGBoost)",
            "cv_roc_auc": None,
            "test_roc_auc": final_blend_auc,
            "best_params": BLEND_WEIGHTS,
        }
    )

    results_df = pd.DataFrame(results)
    print("\n--- V3 Model & Blend ROC AUC Summary (test_df) ---")
    print(results_df.to_string(index=False))
    print(f"\nFinal Blended Test ROC AUC: {final_blend_auc:.6f}")

    return blend_prob, final_blend_auc, results_df


if __name__ == "__main__":
    run_v3()
