import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from V2 import tune_model_cv
from model import MODEL_CONFIGS, TARGET_COL, TARGET_MAP, prepare_datasets_80_20
from preprocessing import test_dataset


def _resolve_path(file_path):
    """Resolve relative paths against the project directory."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def _fast_auc(y_true, y_score, n_pos, denom, offset):
    """Fast rank-sum ROC AUC for continuous probability arrays."""
    order = np.argsort(y_score, kind="quicksort")
    return (np.flatnonzero(y_true[order]).sum() + n_pos - offset) / denom


def find_best_blend(
    temp_file="temp.csv",
    train_file="train.csv",
    blend_col="blend_prob",
    save_blend_file="v5_best_blend.json",
):
    """Search all (x, y, z) weights in [0.00, 1.00] summing to 1.00 and update temp.csv."""
    temp_path = _resolve_path(temp_file)
    temp_df = pd.read_csv(temp_path)

    train_targets = pd.read_csv(_resolve_path(train_file), usecols=["id", TARGET_COL])
    train_targets[TARGET_COL] = train_targets[TARGET_COL].map(TARGET_MAP)
    y_actual = (
        temp_df[["id"]]
        .merge(train_targets, on="id", how="left")[TARGET_COL]
        .to_numpy()
    )

    cb = temp_df["catboost"].to_numpy()
    xgb = temp_df["xgboost"].to_numpy()
    lgb = temp_df["lightgbm"].to_numpy()

    n_pos = int(y_actual.sum())
    denom = n_pos * (len(y_actual) - n_pos)
    offset = n_pos * (n_pos + 1) / 2

    best_fast_auc = -1.0
    best_weights = (0.0, 0.0, 0.0)

    for xi in range(101):
        x = xi / 100.0
        for yi in range(101 - xi):
            zi = 100 - xi - yi
            y_w = yi / 100.0
            z = zi / 100.0

            blend_score = x * cb + y_w * xgb + z * lgb
            auc = _fast_auc(y_actual, blend_score, n_pos, denom, offset)
            if auc > best_fast_auc:
                best_fast_auc = auc
                best_weights = (x, y_w, z)

    # Confirm exact sklearn ROC AUC across the grid winner and single-model corners
    candidates = [best_weights, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    best_auc = -1.0
    best_blend_prob = None
    for x, y_w, z in candidates:
        prob = x * cb + y_w * xgb + z * lgb
        auc = roc_auc_score(y_actual, prob)
        if auc > best_auc:
            best_auc = auc
            best_weights = (x, y_w, z)
            best_blend_prob = prob

    temp_df[blend_col] = best_blend_prob
    temp_df.to_csv(temp_path, index=False)

    best_x, best_y, best_z = best_weights
    blend_summary = {
        "weights": {"catboost": best_x, "xgboost": best_y, "lightgbm": best_z},
        "best_blend_roc_auc": float(best_auc),
        "individual_roc_auc": {
            "catboost": float(roc_auc_score(y_actual, cb)),
            "xgboost": float(roc_auc_score(y_actual, xgb)),
            "lightgbm": float(roc_auc_score(y_actual, lgb)),
        },
    }

    blend_json_path = _resolve_path(save_blend_file)
    with open(blend_json_path, "w", encoding="utf-8") as f:
        json.dump(blend_summary, f, indent=2)

    print(f"Updated {temp_path} with '{blend_col}' column.")
    print(f"Saved best blend summary to: {blend_json_path}")
    print(
        f"Best Weights -> CatBoost (x): {best_x:.2f}, "
        f"XGBoost (y): {best_y:.2f}, LightGBM (z): {best_z:.2f}"
    )
    print(f"Best Blend ROC AUC (temp.csv): {best_auc:.6f}")
    return best_weights, best_auc, temp_df


def _load_or_tune_params(
    X_train, y_train, X_test, params_file="v4_best_params.json", model_configs=MODEL_CONFIGS
):
    """Load tuned params from v4_best_params.json if present, else tune via 5-Fold CV."""
    params_path = _resolve_path(params_file)
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        return {name: saved[name]["best_params"] for name in ("CatBoost", "XGBoost", "LightGBM")}

    tuned = {}
    for name in ("CatBoost", "XGBoost", "LightGBM"):
        cfg = model_configs[name]
        best_params, _, _ = tune_model_cv(
            cfg["model_cls"],
            cfg["fixed_params"],
            cfg["param_grid"],
            X_train,
            y_train,
            X_test,
        )
        tuned[name] = best_params
    return tuned


def get_v5_models(
    X_train,
    y_train,
    X_test,
    weights,
    params_file="v4_best_params.json",
    cache_path="best_models_v5.pkl",
    model_configs=MODEL_CONFIGS,
):
    """Load or fit the CatBoost/XGBoost/LightGBM models needed for the best blend."""
    active_names = [
        name
        for name, w in zip(("CatBoost", "XGBoost", "LightGBM"), weights)
        if w > 0.0
    ]

    full_cache = _resolve_path(cache_path)
    if full_cache.exists():
        cached = joblib.load(full_cache)
        if all(name in cached for name in active_names):
            print(f"Loaded V5 models {active_names} from: {full_cache}")
            return cached

    best_params = _load_or_tune_params(
        X_train, y_train, X_test, params_file=params_file, model_configs=model_configs
    )

    fitted = {}
    for name in active_names:
        cfg = model_configs[name]
        print(f"Fitting {name} with tuned params {best_params[name]}...")
        model = cfg["model_cls"](**cfg["fixed_params"], **best_params[name])
        model.fit(X_train, y_train)
        fitted[name] = model

    joblib.dump(fitted, full_cache)
    print(f"Saved V5 models to: {full_cache}")
    return fitted


def create_submission(
    output_file="submission5.csv",
    temp_file="temp.csv",
    train_file="train.csv",
    params_file="v4_best_params.json",
    blend_file="v5_best_blend.json",
    cache_path="best_models_v5.pkl",
    model_configs=MODEL_CONFIGS,
):
    """Optimize blend weights on temp.csv, predict on test_dataset, and save submission5.csv."""
    weights, _, _ = find_best_blend(
        temp_file=temp_file,
        train_file=train_file,
        save_blend_file=blend_file,
    )
    best_x, best_y, best_z = weights

    _, _, X_train, y_train, X_test, _, X_test_dataset, _ = prepare_datasets_80_20()
    models = get_v5_models(
        X_train,
        y_train,
        X_test,
        weights=weights,
        params_file=params_file,
        cache_path=cache_path,
        model_configs=model_configs,
    )

    final_probs = np.zeros(len(X_test_dataset))
    for name, w in zip(("CatBoost", "XGBoost", "LightGBM"), (best_x, best_y, best_z)):
        if w > 0.0:
            final_probs += w * models[name].predict_proba(X_test_dataset)[:, 1]

    submission_df = pd.DataFrame(
        {
            "id": test_dataset["id"],
            "attrition": final_probs,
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
