import numpy as np
import pandas as pd

LOG_COLS = [
    "monthly_income",
    "years_since_promotion",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
]

ONE_HOT_COLS = [
    "gender",
    "marital_status",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

EDUCATION_ORDER = {
    "High School": 0,
    "Bachelors": 1,
    "Masters": 2,
    "PhD": 3,
}


def apply_log_transform(df):
    """Apply log1p transformation to skewed numerical columns."""
    df[LOG_COLS] = np.log1p(df[LOG_COLS])
    return df


def apply_one_hot_encoding(df):
    """One-hot encode categorical columns, dropping one category per column."""
    return pd.get_dummies(df, columns=ONE_HOT_COLS, drop_first=True, dtype=int)


def apply_education_encoding(df):
    """Apply hierarchical (ordinal) encoding to education_level."""
    df["education_level"] = df["education_level"].map(EDUCATION_ORDER)
    return df


def preprocess_data(df):
    """Apply all preprocessing steps to a dataframe."""
    df = df.copy()
    df = apply_log_transform(df)
    df = apply_one_hot_encoding(df)
    df = apply_education_encoding(df)
    return df


train_dataset = preprocess_data(pd.read_csv("train.csv"))
test_dataset = preprocess_data(pd.read_csv("test.csv"))

if __name__ == "__main__":
    print("train_dataset shape:", train_dataset.shape)
    print("test_dataset shape:", test_dataset.shape)
