import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from model import (
    MODEL_CONFIGS,
    prepare_datasets_80_20,
    save_best_model,
)


def tune_model_cv(
    model_cls,
    fixed_params,
    param_grid,
    X_train,
    y_train,
    X_test,
    n_splits=5,
    random_state=42,
):
    """Tune a model with Stratified K-Fold CV on train_df and average fold predictions on test_df."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    best_params = None
    best_cv_auc = -1.0
    best_test_probs = None

    for params in ParameterGrid(param_grid):
        oof_probs = np.zeros(len(X_train))
        test_probs = np.zeros(len(X_test))

        for tr_idx, va_idx in skf.split(X_train, y_train):
            model = model_cls(**fixed_params, **params)
            model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

            oof_probs[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            test_probs += model.predict_proba(X_test)[:, 1] / n_splits

        cv_auc = roc_auc_score(y_train, oof_probs)
        if cv_auc > best_cv_auc:
            best_cv_auc = cv_auc
            best_params = params
            best_test_probs = test_probs

    return best_params, best_cv_auc, best_test_probs


def get_v2_splits():
    """Return the 80/20 stratified train_df/test_df splits and scaled arrays."""
    return prepare_datasets_80_20()


def run_v2(model_configs=MODEL_CONFIGS, n_splits=5, save_path="best_model_v2.pkl"):
    """Run V2 pipeline with 80/20 split, engineered features, and 5-Fold Stratified CV."""
    train_df, test_df, X_train, y_train, X_test, y_test, X_test_dataset, _ = (
        get_v2_splits()
    )

    print("V2 80/20 Split Shapes:")
    print(f"  train_df: {train_df.shape} | X_train: {X_train.shape}")
    print(f"  test_df : {test_df.shape}  | X_test : {X_test.shape}")
    print(f"  X_test_dataset (scaled, not fitted): {X_test_dataset.shape}")

    results = []
    test_predictions = {}

    for name, config in model_configs.items():
        print(f"\nRunning {n_splits}-Fold Stratified CV for {name}...")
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
            f"5-Fold CV ROC AUC: {cv_auc:.4f} | Test ROC AUC: {test_auc:.4f}"
        )

        test_predictions[name] = test_probs
        results.append(
            {
                "model": name,
                "cv_roc_auc": cv_auc,
                "test_roc_auc": test_auc,
                "best_params": best_params,
            }
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values("test_roc_auc", ascending=False)
        .reset_index(drop=True)
    )

    print("\n--- V2 Model Comparison (80/20 Split + 5-Fold Stratified CV) ---")
    print(results_df.to_string(index=False))

    best_name = results_df.loc[0, "model"]
    best_params = results_df.loc[0, "best_params"]
    best_cfg = model_configs[best_name]

    print(f"\nRefitting Best Model ({best_name}) on full 80% train_df...")
    best_model = best_cfg["model_cls"](**best_cfg["fixed_params"], **best_params)
    best_model.fit(X_train, y_train)

    if save_path:
        save_best_model(best_model, save_path)

    return best_name, best_model, results_df


if __name__ == "__main__":
    run_v2()
