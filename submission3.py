from pathlib import Path

import joblib
import pandas as pd

from V2 import get_v2_splits, run_v2
from preprocessing import test_dataset


def _resolve_path(file_path):
    """Resolve relative paths against the project directory."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def get_v2_top_model(model_path="best_model_v2.pkl"):
    """Load the saved V2 top model if present, otherwise run V2 to train and save it."""
    full_path = _resolve_path(model_path)
    if full_path.exists():
        loaded = joblib.load(full_path)
        print(f"Loaded V2 top model ({type(loaded).__name__}) from: {full_path}")
        return loaded

    print("Saved V2 top model not found. Running V2 pipeline...")
    _, best_model, _ = run_v2(save_path=str(full_path))
    return best_model


def create_submission(output_file="submission3.csv", model_path="best_model_v2.pkl"):
    """Predict attrition probabilities on test_dataset using V2's top model and save CSV."""
    _, _, _, _, _, _, X_test_dataset, _ = get_v2_splits()

    top_model = get_v2_top_model(model_path=model_path)
    attrition_probs = top_model.predict_proba(X_test_dataset)[:, 1]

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
