# Predicting Employee Attrition

A simple, end-to-end machine learning solution inspired by the **Kaggle Playground Series - Season 6, Episode 12 (*Predicting Employee Attrition*)** challenge — predicting whether an employee will leave the company (**Yes / No**) using employee, compensation, workload, and satisfaction data, evaluated by **ROC AUC**.

---

## How the Codebase Works

The project is split into five clean steps, each in its own file:

### 1. `eda.ipynb` — Explore the Data
Looks at `train.csv` (699,689 rows, 29 columns) to understand the data before modeling:
- Plots histograms for all numerical columns and checks skewness (finding right-skewed columns like `years_since_promotion`, `overtime_hours_per_week`, `business_travel_days_per_year`, `monthly_income`, `stock_option_level`, and `num_prior_companies`).
- Plots box plots to spot outliers.
- Checks for missing values (`0`) and duplicate rows (`0`).
- Checks category counts such as `education_level`.

### 2. `preprocessing.py` — Clean & Transform Features
Prepares `train.csv` as `train_dataset` and `test.csv` as `test_dataset` using three simple steps:
- **Log Transform (`np.log1p`)**: Reduces skewness on `monthly_income`, `years_since_promotion`, `overtime_hours_per_week`, and `business_travel_days_per_year`.
- **One-Hot Encoding (`drop_first=True`)**: Converts categorical columns (`gender`, `marital_status`, `department`, `job_role`, `work_mode`, `uses_ai_tools_at_work`) into `0`/`1` columns while dropping one category per column to avoid redundancy.
- **Hierarchical (Ordinal) Encoding**: Maps `education_level` in order: `High School → 0`, `Bachelors → 1`, `Masters → 2`, `PhD → 3`.

### 3. `model.py` — Split, Scale, Tune & Save Best Model
Takes `train_dataset` and `test_dataset` from `preprocessing.py`:
- Splits `train_dataset` into **70% `train_df`**, **20% `test_df`**, and **10% `val_df`** (stratified on `attrition`).
- Fits `StandardScaler` on `train_df` and transforms `train_df`, `test_df`, `val_df`, and `test_dataset` (dropping `id` so it isn't leaked into training).
- Tunes 5 models over `ParameterGrid` using `val_df` **ROC AUC** and compares their best versions on `test_df`:
  - **CatBoost** (GPU)
  - **XGBoost** (CUDA GPU)
  - **LightGBM**
  - **Random Forest**
  - **Logistic Regression**
- Saves the overall winning model to `best_model.pkl`.

### 4. `evaluation.py` — Compare All Tuned Models
Reuses `model.py` to evaluate the best tuned version of every model on `test_df`:
- Prints a comparison table sorted by **Test ROC AUC** along with Accuracy, Precision, Recall, and F1-score.
- Prints the confusion matrix and classification report for the winning model.
- Saves a combined ROC curve comparison plot to `roc_comparison.png`.

### 5. `smote.py` — Test Class Balancing with SMOTE
Checks whether balancing the imbalanced `attrition` classes improves ROC AUC:
- Applies **SMOTE** only on `train_df` to oversample `Yes` (`1`) until it matches `No` (`0`) 50/50 (`train_smote_df`).
- Tunes and evaluates all 5 models both **without SMOTE** and **with SMOTE** on the same `val_df` and `test_df`.
- Prints a side-by-side ROC AUC comparison table.

---
