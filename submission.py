from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier

from model import MODEL_CONFIGS, prepare_datasets, tune_model
from preprocessing import test_dataset


def get_catboost_model(X_train, y_train, X_val, y_val, model_path="best_model.pkl"):
    """Load saved CatBoost model if present, otherwise tune CatBoost without SMOTE."""
    full_path = Path(__file__).resolve().parent / model_path
    if full_path.exists():
        loaded = joblib.load(full_path)
        if isinstance(loaded, CatBoostClassifier):
            print(f"Loaded saved CatBoost model from: {full_path}")
            return loaded

    print("Tuning CatBoost (without SMOTE)...")
    cfg = MODEL_CONFIGS["CatBoost"]
    best_model, best_params, val_auc = tune_model(
        cfg["model_cls"],
        cfg["fixed_params"],
        cfg["param_grid"],
        X_train,
        y_train,
        X_val,
        y_val,
    )
    print(f"CatBoost | Best Params: {best_params} | Val ROC AUC: {val_auc:.4f}")
    return best_model


def create_submission(output_file="submission.csv", model_path="best_model.pkl"):
    """Predict attrition probabilities on test_dataset using CatBoost (no SMOTE) and save CSV."""
    X_train, y_train, _, _, X_val, y_val, X_test_dataset, _ = prepare_datasets()

    catboost_model = get_catboost_model(
        X_train, y_train, X_val, y_val, model_path=model_path
    )

    attrition_probs = catboost_model.predict_proba(X_test_dataset)[:, 1]

    submission_df = pd.DataFrame(
        {
            "id": test_dataset["id"],
            "attrition": attrition_probs,
        }
    )

    output_path = Path(__file__).resolve().parent / output_file
    submission_df.to_csv(output_path, index=False)

    print(f"Saved submission to: {output_path}")
    print(f"Submission shape: {submission_df.shape}")
    print(submission_df.head())
    return submission_df


if __name__ == "__main__":
    create_submission()
