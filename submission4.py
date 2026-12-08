from pathlib import Path

import joblib
import pandas as pd

from V2 import get_v2_splits
from V3 import BLEND_WEIGHTS, compute_blend_probability, run_v3
from model import MODEL_CONFIGS
from preprocessing import test_dataset


def _resolve_path(file_path):
    """Resolve relative paths against the project directory."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def _fit_v3_model(name, params, X_train, y_train, model_configs):
    """Fit a V3 model on full training split using its tuned params."""
    cfg = model_configs[name]
    model = cfg["model_cls"](**cfg["fixed_params"], **params)
    model.fit(X_train, y_train)
    return model


def get_v3_top_predictor(
    X_train,
    y_train,
    model_path="best_model_v3.pkl",
    model_configs=None,
    n_splits=5,
):
    """Load saved V3 top predictor bundle or run V3 to fit and cache the winner."""
    full_path = _resolve_path(model_path)
    if full_path.exists():
        bundle = joblib.load(full_path)
        print(f"Loaded V3 top predictor ({bundle['top_name']}) from: {full_path}")
        return bundle

    if model_configs is None:
        model_configs = {name: MODEL_CONFIGS[name] for name in BLEND_WEIGHTS}

    _, _, results_df = run_v3(model_configs=model_configs, n_splits=n_splits)
    ranked = results_df.sort_values("test_roc_auc", ascending=False).reset_index(
        drop=True
    )
    top_name = ranked.loc[0, "model"]
    print(
        f"\nSelected V3 Top Model: {top_name} "
        f"(Test ROC AUC = {ranked.loc[0, 'test_roc_auc']:.6f})"
    )

    params_by_model = {
        row["model"]: row["best_params"]
        for _, row in results_df.iterrows()
        if row["model"] in model_configs
    }

    if top_name.startswith("Blend"):
        models = {
            name: _fit_v3_model(
                name, params_by_model[name], X_train, y_train, model_configs
            )
            for name in BLEND_WEIGHTS
        }
    else:
        models = {
            top_name: _fit_v3_model(
                top_name, params_by_model[top_name], X_train, y_train, model_configs
            )
        }

    bundle = {"top_name": top_name, "models": models}
    joblib.dump(bundle, full_path)
    print(f"Saved V3 top predictor to: {full_path}")
    return bundle


def predict_v3_probabilities(bundle, X_test_dataset):
    """Predict attrition probabilities using the V3 top model or blend."""
    top_name = bundle["top_name"]
    models = bundle["models"]

    if top_name.startswith("Blend"):
        return compute_blend_probability(
            catboost_prob=models["CatBoost"].predict_proba(X_test_dataset)[:, 1],
            lightgbm_prob=models["LightGBM"].predict_proba(X_test_dataset)[:, 1],
            xgboost_prob=models["XGBoost"].predict_proba(X_test_dataset)[:, 1],
        )

    return models[top_name].predict_proba(X_test_dataset)[:, 1]


def create_submission(
    output_file="submission4.csv",
    model_path="best_model_v3.pkl",
    model_configs=None,
    n_splits=5,
):
    """Predict attrition probabilities on test_dataset using V3's top model and save CSV."""
    _, _, X_train, y_train, _, _, X_test_dataset, _ = get_v2_splits()

    bundle = get_v3_top_predictor(
        X_train,
        y_train,
        model_path=model_path,
        model_configs=model_configs,
        n_splits=n_splits,
    )
    attrition_probs = predict_v3_probabilities(bundle, X_test_dataset)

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
