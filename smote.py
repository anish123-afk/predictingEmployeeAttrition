import pandas as pd
from imblearn.over_sampling import SMOTE

from model import MODEL_CONFIGS, TARGET_COL, prepare_datasets, tune_all_models


def apply_smote(X_train, y_train, random_state=42):
    """Apply SMOTE on training features to balance Yes (1) and No (0) classes."""
    smote = SMOTE(sampling_strategy="auto", random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    X_train_smote = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_train_smote = pd.Series(y_resampled, name=y_train.name)

    train_smote_df = X_train_smote.copy()
    train_smote_df[TARGET_COL] = y_train_smote.values
    return X_train_smote, y_train_smote, train_smote_df


def compare_with_and_without_smote(base_results_df, smote_results_df):
    """Combine test & val ROC AUC results for models trained with and without SMOTE."""
    base_df = base_results_df.rename(
        columns={
            "val_roc_auc": "val_auc_without_smote",
            "test_roc_auc": "roc_auc_without_smote",
            "best_params": "best_params_without_smote",
        }
    )
    smote_df = smote_results_df.rename(
        columns={
            "val_roc_auc": "val_auc_with_smote",
            "test_roc_auc": "roc_auc_with_smote",
            "best_params": "best_params_with_smote",
        }
    )

    comparison_df = pd.merge(base_df, smote_df, on="model")
    comparison_df["roc_auc_diff"] = (
        comparison_df["roc_auc_with_smote"] - comparison_df["roc_auc_without_smote"]
    )
    comparison_df["best_overall_roc_auc"] = comparison_df[
        ["roc_auc_without_smote", "roc_auc_with_smote"]
    ].max(axis=1)

    comparison_df = comparison_df.sort_values(
        "best_overall_roc_auc", ascending=False
    ).reset_index(drop=True)
    return comparison_df


def run_smote_experiment(model_configs=MODEL_CONFIGS, random_state=42):
    """Train all models without and with SMOTE on train_df and compare Test ROC AUC."""
    X_train, y_train, X_test, y_test, X_val, y_val, _, _ = prepare_datasets()

    print("Class counts in train_df BEFORE SMOTE:")
    print(y_train.value_counts().rename(index={0: "No (0)", 1: "Yes (1)"}))

    X_train_smote, y_train_smote, train_smote_df = apply_smote(
        X_train, y_train, random_state=random_state
    )

    print("\nClass counts in train_smote_df AFTER SMOTE:")
    print(
        train_smote_df[TARGET_COL]
        .value_counts()
        .rename(index={0: "No (0)", 1: "Yes (1)"})
    )
    print(f"train_smote_df shape: {train_smote_df.shape}")

    print("\n=== Training & Tuning WITHOUT SMOTE ===")
    base_models, base_results_df = tune_all_models(
        X_train, y_train, X_val, y_val, X_test, y_test, model_configs=model_configs
    )

    print("\n=== Training & Tuning WITH SMOTE (train_smote_df) ===")
    smote_models, smote_results_df = tune_all_models(
        X_train_smote,
        y_train_smote,
        X_val,
        y_val,
        X_test,
        y_test,
        model_configs=model_configs,
    )

    comparison_df = compare_with_and_without_smote(base_results_df, smote_results_df)

    print("\n--- ROC AUC Comparison: Without SMOTE vs With SMOTE (Test Set) ---")
    display_cols = [
        "model",
        "roc_auc_without_smote",
        "roc_auc_with_smote",
        "roc_auc_diff",
        "val_auc_without_smote",
        "val_auc_with_smote",
    ]
    print(comparison_df[display_cols].to_string(index=False))

    return train_smote_df, base_models, smote_models, comparison_df


if __name__ == "__main__":
    run_smote_experiment()
