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

ENGINEERED_COLS = [
    "income_per_year_exp",
    "income_per_job_level",
    "tenure_ratio",
    "promotion_lag",
    "workload_stress",
    "support_vs_burnout",
    "review_vs_rating_diff",
]


def add_engineered_features(df):
    """Create domain-specific ratio and interaction features."""
    df["income_per_year_exp"] = df["monthly_income"] / (df["total_working_years"] + 1)
    df["income_per_job_level"] = df["monthly_income"] / (df["job_level"] + 1)
    df["tenure_ratio"] = df["years_at_company"] / (df["total_working_years"] + 1)
    df["promotion_lag"] = df["years_since_promotion"] / (df["years_at_company"] + 1)
    df["workload_stress"] = df["overtime_hours_per_week"] * df["burnout_score"]
    df["support_vs_burnout"] = df["manager_support_score"] - df["burnout_score"]
    df["review_vs_rating_diff"] = df["last_review_score"] - df["performance_rating"]
    return df


def apply_skewed_log_transform(df, cols=ENGINEERED_COLS, threshold=0.7, skewed_cols=None):
    """Apply log1p to engineered columns with skewness > 0.7 or < -0.7."""
    if skewed_cols is None:
        skewed_cols = [
            col for col in cols if df[col].skew() > threshold or df[col].skew() < -threshold
        ]
    for col in skewed_cols:
        if df[col].min() >= 0:
            df[col] = np.log1p(df[col])
        else:
            df[col] = np.log1p(df[col] - df[col].min())
    return df, skewed_cols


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


def preprocess_data(df, skewed_engineered_cols=None, return_skewed_cols=False):
    """Apply feature engineering, log transforms, and encodings to a dataframe."""
    df = df.copy()
    df = add_engineered_features(df)
    df, skewed_engineered_cols = apply_skewed_log_transform(
        df, skewed_cols=skewed_engineered_cols
    )
    df = apply_log_transform(df)
    df = apply_one_hot_encoding(df)
    df = apply_education_encoding(df)
    if return_skewed_cols:
        return df, skewed_engineered_cols
    return df


train_dataset, SKEWED_ENGINEERED_COLS = preprocess_data(
    pd.read_csv("train.csv"), return_skewed_cols=True
)
test_dataset = preprocess_data(
    pd.read_csv("test.csv"), skewed_engineered_cols=SKEWED_ENGINEERED_COLS
)

if __name__ == "__main__":
    print("Skewed engineered cols log-transformed:", SKEWED_ENGINEERED_COLS)
    print("train_dataset shape:", train_dataset.shape)
    print("test_dataset shape:", test_dataset.shape)
