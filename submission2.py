from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from V2 import tune_model_cv
from model import MODEL_CONFIGS, prepare_datasets_80_20
from preprocessing import test_dataset


def _resolve_path(file_path):
    """Resolve relative paths against the project directory."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def get_catboost_v2_model(
    X_train, y_train, X_test, y_test, model_path="best_catboost_v2.pkl", n_splits=5
):
    """Load saved V2 CatBoost model if present, otherwise tune with 5-Fold CV and refit."""
    full_path = _resolve_path(model_path)
    if full_path.exists():
        loaded = joblib.load(full_path)
        if isinstance(loaded, CatBoostClassifier):
            print(f"Loaded saved CatBoost V2 model from: {full_path}")
            return loaded

    print(f"Tuning CatBoost V2 ({n_splits}-Fold Stratified CV)...")
    cfg = MODEL_CONFIGS["CatBoost"]
    best_params, cv_auc, test_probs = tune_model_cv(
        cfg["model_cls"],
        cfg["fixed_params"],
        cfg["param_grid"],
        X_train,
        y_train,
        X_test,
        n_splits=n_splits,
    )
    test_auc = roc_auc_score(y_test, test_probs)
    print(
        f"CatBoost V2 | Best Params: {best_params} | "
        f"{n_splits}-Fold CV ROC AUC: {cv_auc:.4f} | Test ROC AUC: {test_auc:.4f}"
    )

    best_model = cfg["model_cls"](**cfg["fixed_params"], **best_params)
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, full_path)
    print(f"Saved CatBoost V2 model to: {full_path}")
    return best_model


def create_submission(
    output_file="submission2.csv", model_path="best_catboost_v2.pkl", n_splits=5
):
    """Predict attrition probabilities on test_dataset using CatBoost V2 and save CSV."""
    _, _, X_train, y_train, X_test, y_test, X_test_dataset, _ = (
        prepare_datasets_80_20()
    )

    catboost_model = get_catboost_v2_model(
        X_train,
        y_train,
        X_test,
        y_test,
        model_path=model_path,
        n_splits=n_splits,
    )

    attrition_probs = catboost_model.predict_proba(X_test_dataset)[:, 1]

    submission_df = pd.DataFrame(
        {
            "id": test_dataset["id"],
            "attrition": attrition_probs,
        }
    )

    output_path = _resolve_path(output_file)
    submission_df.to_csv(output_path, index=False)

    print(f"Saved submission to: {output_path}")
    print(f"Submission shape: {submission_df.shape}")
    print(submission_df.head())
    return submission_df


if __name__ == "__main__":
    create_submission()
