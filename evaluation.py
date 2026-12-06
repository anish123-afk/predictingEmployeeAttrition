import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from model import MODEL_CONFIGS, prepare_datasets, tune_all_models


def evaluate_model(name, model, X_test, y_test, val_roc_auc=None, best_params=None):
    """Evaluate a fitted model on test data and return classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "model": name,
        "val_roc_auc": val_roc_auc,
        "test_roc_auc": roc_auc_score(y_test, y_prob),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "best_params": best_params,
    }


def compare_models(trained_models, results_df, X_test, y_test):
    """Compare each model's best hyperparameter version on test_df sorted by ROC AUC."""
    meta = results_df.set_index("model")
    rows = []

    for name, model in trained_models.items():
        row = evaluate_model(
            name=name,
            model=model,
            X_test=X_test,
            y_test=y_test,
            val_roc_auc=meta.loc[name, "val_roc_auc"],
            best_params=meta.loc[name, "best_params"],
        )
        rows.append(row)

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values("test_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    return comparison_df


def plot_roc_curves(trained_models, X_test, y_test, save_path="roc_comparison.png"):
    """Plot ROC curves for all tuned models on test_df."""
    plt.figure(figsize=(9, 6))

    curves = []
    for name, model in trained_models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        curves.append((auc, name, fpr, tpr))

    for auc, name, fpr, tpr in sorted(curves, reverse=True):
        plt.plot(fpr, tpr, label=f"{name} (ROC AUC = {auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Baseline (0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison Across Tuned Models (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def print_best_model_details(best_name, best_model, comparison_df, X_test, y_test):
    """Print detailed evaluation for the winning model."""
    best_row = comparison_df.iloc[0]
    y_pred = best_model.predict(X_test)

    print("\n" + "=" * 65)
    print(f"BEST MODEL (Highest Test ROC AUC): {best_name}")
    print(f"Test ROC AUC : {best_row['test_roc_auc']:.4f}")
    print(f"Val ROC AUC  : {best_row['val_roc_auc']:.4f}")
    print(f"Best Params  : {best_row['best_params']}")
    print("=" * 65)

    print("\nConfusion Matrix (test_df):")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report (test_df):")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))


def run_evaluation(model_configs=MODEL_CONFIGS, plot=True, save_path="roc_comparison.png"):
    """Tune all models, compare their best versions by ROC AUC, and report the winner."""
    X_train, y_train, X_test, y_test, X_val, y_val, _, _ = prepare_datasets()

    trained_models, results_df = tune_all_models(
        X_train, y_train, X_val, y_val, X_test, y_test, model_configs=model_configs
    )

    comparison_df = compare_models(trained_models, results_df, X_test, y_test)
    best_name = comparison_df.loc[0, "model"]
    best_model = trained_models[best_name]

    print("\n--- Final Model Comparison (Best Tuned Version of Each Model) ---")
    print(comparison_df.to_string(index=False))

    print_best_model_details(best_name, best_model, comparison_df, X_test, y_test)

    if plot:
        plot_roc_curves(trained_models, X_test, y_test, save_path=save_path)

    return best_name, best_model, comparison_df


if __name__ == "__main__":
    run_evaluation()
