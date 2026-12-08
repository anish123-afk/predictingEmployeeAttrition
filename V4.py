import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from V2 import tune_model_cv
from model import MODEL_CONFIGS, prepare_datasets_80_20

V4_MODELS = ("CatBoost", "XGBoost", "LightGBM")


def _resolve_path(file_path):
    """Resolve relative paths against the project directory."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def run_v4(
    model_names=V4_MODELS,
    model_configs=MODEL_CONFIGS,
    n_splits=5,
    params_file="v4_best_params.json",
    output_csv="temp.csv",
):
    """Tune CatBoost, XGBoost, and LightGBM via 5-fold CV, save best params, and write temp.csv for test_df."""
    train_df, test_df, X_train, y_train, X_test, y_test, _, _ = (
        prepare_datasets_80_20()
    )

    print("V4 80/20 Split Shapes:")
    print(f"  train_df: {train_df.shape} | X_train: {X_train.shape}")
    print(f"  test_df : {test_df.shape}  | X_test : {X_test.shape}")

    best_params_summary = {}
    temp_data = {"id": test_df["id"].values}

    for name in model_names:
        config = model_configs[name]
        print(f"\nTuning {name} ({n_splits}-Fold Stratified CV)...")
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

        best_params_summary[name] = {
            "best_params": best_params,
            "cv_roc_auc": float(cv_auc),
            "test_roc_auc": float(test_auc),
        }

        temp_data[name.lower()] = test_probs

    params_path = _resolve_path(params_file)
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(best_params_summary, f, indent=2)
    print(f"\nSaved best params for all 3 models to: {params_path}")

    temp_df = pd.DataFrame(temp_data)
    csv_path = _resolve_path(output_csv)
    temp_df.to_csv(csv_path, index=False)

    print(f"Saved test_df predictions to: {csv_path}")
    print(f"temp.csv shape: {temp_df.shape}")
    print(temp_df.head())
    return best_params_summary, temp_df


if __name__ == "__main__":
    run_v4()
