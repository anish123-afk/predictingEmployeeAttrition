from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from preprocessing import test_dataset, train_dataset

TARGET_COL = "attrition"
ID_COL = "id"
TARGET_MAP = {"No": 0, "Yes": 1}

MODEL_CONFIGS = {
    "CatBoost": {
        "model_cls": CatBoostClassifier,
        "fixed_params": {"task_type": "GPU", "random_seed": 42, "verbose": 0},
        "param_grid": {
            "iterations": [300, 500],
            "depth": [4, 6],
            "learning_rate": [0.05, 0.1],
        },
    },
    "XGBoost": {
        "model_cls": XGBClassifier,
        "fixed_params": {
            "tree_method": "hist",
            "device": "cuda",
            "eval_metric": "logloss",
            "random_state": 42,
        },
        "param_grid": {
            "n_estimators": [200, 400],
            "max_depth": [4, 6],
            "learning_rate": [0.05, 0.1],
        },
    },
    "LightGBM": {
        "model_cls": LGBMClassifier,
        "fixed_params": {"n_jobs": -1, "random_state": 42, "verbose": -1},
        "param_grid": {
            "n_estimators": [200, 400],
            "num_leaves": [31, 63],
            "learning_rate": [0.05, 0.1],
        },
    },
    "RandomForest": {
        "model_cls": RandomForestClassifier,
        "fixed_params": {"n_jobs": -1, "random_state": 42},
        "param_grid": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20],
        },
    },
    "LogisticRegression": {
        "model_cls": LogisticRegression,
        "fixed_params": {"max_iter": 1000, "random_state": 42},
        "param_grid": {
            "C": [0.01, 0.1, 1.0, 10.0],
        },
    },
}


def split_data(df, target_col=TARGET_COL, random_state=42):
    """Split dataset into 70% train_df, 20% test_df, and 10% val_df stratified by target."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df[target_col],
        random_state=random_state,
    )
    test_df, val_df = train_test_split(
        temp_df,
        test_size=1 / 3,
        stratify=temp_df[target_col],
        random_state=random_state,
    )
    return train_df, test_df, val_df


def split_data_80_20(df, target_col=TARGET_COL, random_state=42):
    """Split dataset into 80% train_df and 20% test_df stratified by target."""
    return train_test_split(
        df,
        test_size=0.20,
        stratify=df[target_col],
        random_state=random_state,
    )


def _scale_splits(train_df, other_dfs, feature_cols):
    """Fit StandardScaler on train_df and transform train_df plus each df in other_dfs."""
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train_df[feature_cols]),
        columns=feature_cols,
        index=train_df.index,
    )
    scaled_others = [
        pd.DataFrame(
            scaler.transform(df[feature_cols]),
            columns=feature_cols,
            index=df.index,
        )
        for df in other_dfs
    ]
    return X_train, scaled_others, scaler


def scale_features(train_df, test_df, val_df, final_test_df, feature_cols):
    """Fit StandardScaler on train_df and transform train, test, val, and test_dataset."""
    X_train, (X_test, X_val, X_test_dataset), scaler = _scale_splits(
        train_df, [test_df, val_df, final_test_df], feature_cols
    )
    return X_train, X_test, X_val, X_test_dataset, scaler


def prepare_datasets_80_20(train_data=train_dataset, test_data=test_dataset):
    """Split train_dataset (80/20 stratified), encode target, and scale features."""
    train_df, test_df = split_data_80_20(train_data)
    feature_cols = [col for col in train_data.columns if col not in (ID_COL, TARGET_COL)]

    X_train, (X_test, X_test_dataset), scaler = _scale_splits(
        train_df, [test_df, test_data], feature_cols
    )

    y_train = train_df[TARGET_COL].map(TARGET_MAP)
    y_test = test_df[TARGET_COL].map(TARGET_MAP)

    return train_df, test_df, X_train, y_train, X_test, y_test, X_test_dataset, scaler


def prepare_datasets(train_data=train_dataset, test_data=test_dataset):
    """Split train_dataset (70/20/10 stratified), encode target, and scale features."""
    train_df, test_df, val_df = split_data(train_data)
    feature_cols = [col for col in train_data.columns if col not in (ID_COL, TARGET_COL)]

    X_train, X_test, X_val, X_test_dataset, scaler = scale_features(
        train_df, test_df, val_df, test_data, feature_cols
    )

    y_train = train_df[TARGET_COL].map(TARGET_MAP)
    y_test = test_df[TARGET_COL].map(TARGET_MAP)
    y_val = val_df[TARGET_COL].map(TARGET_MAP)

    return X_train, y_train, X_test, y_test, X_val, y_val, X_test_dataset, scaler


def evaluate_roc_auc(model, X, y):
    """Compute ROC AUC score using predicted positive-class probabilities."""
    y_prob = model.predict_proba(X)[:, 1]
    return roc_auc_score(y, y_prob)


def tune_model(model_cls, fixed_params, param_grid, X_train, y_train, X_val, y_val):
    """Tune a model over param_grid and select parameters with highest validation ROC AUC."""
    best_model = None
    best_params = None
    best_val_auc = -1.0

    for params in ParameterGrid(param_grid):
        model = model_cls(**fixed_params, **params)
        model.fit(X_train, y_train)
        val_auc = evaluate_roc_auc(model, X_val, y_val)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model = model
            best_params = params

    return best_model, best_params, best_val_auc


def tune_all_models(
    X_train, y_train, X_val, y_val, X_test, y_test, model_configs=MODEL_CONFIGS
):
    """Tune all models on train/val, evaluate on test, and return (trained_models, results_df)."""
    results = []
    trained_models = {}

    for name, config in model_configs.items():
        print(f"\nTuning {name}...")
        best_model, best_params, val_auc = tune_model(
            config["model_cls"],
            config["fixed_params"],
            config["param_grid"],
            X_train,
            y_train,
            X_val,
            y_val,
        )
        test_auc = evaluate_roc_auc(best_model, X_test, y_test)
        print(
            f"{name} | Best Params: {best_params} | "
            f"Val ROC AUC: {val_auc:.4f} | Test ROC AUC: {test_auc:.4f}"
        )

        trained_models[name] = best_model
        results.append(
            {
                "model": name,
                "val_roc_auc": val_auc,
                "test_roc_auc": test_auc,
                "best_params": best_params,
            }
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values("test_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    return trained_models, results_df


def save_best_model(model, file_path="best_model.pkl"):
    """Save the best tuned model in the project folder."""
    output_path = Path(file_path)
    if not output_path.is_absolute():
        output_path = Path(__file__).resolve().parent / output_path
    joblib.dump(model, output_path)
    print(f"Saved best model to: {output_path}")
    return output_path


def train_and_select_best_model(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    model_configs=MODEL_CONFIGS,
    save_path="best_model.pkl",
):
    """Tune all models on train/val, pick best by test ROC AUC, and save it."""
    trained_models, results_df = tune_all_models(
        X_train, y_train, X_val, y_val, X_test, y_test, model_configs=model_configs
    )
    best_name = results_df.loc[0, "model"]
    best_model = trained_models[best_name]
    if save_path:
        save_best_model(best_model, save_path)
    return best_name, best_model, results_df


def main():
    X_train, y_train, X_test, y_test, X_val, y_val, X_test_dataset, _ = prepare_datasets()

    print("Split & scaled shapes:")
    print(f"  X_train: {X_train.shape} ({len(X_train) / len(train_dataset):.0%})")
    print(f"  X_test:  {X_test.shape} ({len(X_test) / len(train_dataset):.0%})")
    print(f"  X_val:   {X_val.shape} ({len(X_val) / len(train_dataset):.0%})")
    print(f"  X_test_dataset (scaled, not fitted): {X_test_dataset.shape}")

    best_name, best_model, results_df = train_and_select_best_model(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    print("\n--- Model Comparison (sorted by Test ROC AUC) ---")
    print(results_df.to_string(index=False))
    print(f"\nBest Model: {best_name}")
    return best_name, best_model, results_df, X_test_dataset


if __name__ == "__main__":
    main()
