# AUTHOR : Muhammad Waleed Akram (2023-EE-165)

import pandas as pd

# Scikit‑learn components for building a preprocessing + modelling pipeline
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
# Read the pre‑split Titanic subsets (80% dev, 20% test)
dev = pd.read_csv("dev_df.csv")
test = pd.read_csv("test_df.csv")

# =============================================================================
# 2. SPLIT FEATURES AND TARGET
# =============================================================================
target = "survived"

X_train = dev.drop(columns=[target])   # Feature matrix for training
y_train = dev[target]                  # Target vector for training

X_test = test.drop(columns=[target])   # Feature matrix for testing
y_test = test[target]                  # True labels for testing (present in file)

# =============================================================================
# 3. DROP NOISY / NON‑PREDICTIVE COLUMNS
# =============================================================================
# These columns are identifiers or contain sparse/textual data that cannot be
# directly used by the model. They are removed from both sets.
drop_cols = ["name", "ticket", "cabin", "passengerid"]

X_train = X_train.drop(columns=drop_cols, errors="ignore")
X_test  = X_test.drop(columns=drop_cols, errors="ignore")

# =============================================================================
# 4. IDENTIFY FEATURE TYPES
# =============================================================================
# Numeric features – will be imputed but not encoded
numeric_features = ["age", "sibsp", "parch", "fare", "pclass"]
# Categorical features – will be imputed and one‑hot encoded
categorical_features = ["sex", "embarked"]

# Keep only columns that actually exist in the data (safety check)
numeric_features = [c for c in numeric_features if c in X_train.columns]
categorical_features = [c for c in categorical_features if c in X_train.columns]

# =============================================================================
# 5. PREPROCESSING PIPELINE (ColumnTransformer)
# =============================================================================
# ---- Numeric sub‑pipeline ----
# Fill missing values with the median (robust to outliers).
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# ---- Categorical sub‑pipeline ----
# Step A: Fill missing categories with the most frequent value (mode).
# Step B: One‑hot encode the resulting strings into binary columns.
#         handle_unknown="ignore" ensures unseen test categories do not cause errors.
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine the two sub‑pipelines.
# The ColumnTransformer applies the numeric_transformer only to numeric_features
# and the categorical_transformer only to categorical_features. All other columns
# (none left) would be passed through unchanged.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# =============================================================================
# 6. MODEL – GRADIENT BOOSTING CLASSIFIER
# =============================================================================
# Gradient boosting builds an ensemble of shallow decision trees sequentially.
# Each new tree corrects the residual errors of the current ensemble by fitting
# the negative gradient of the loss function (logistic loss for classification).
# The final prediction is a weighted sum of all tree outputs.
#
# Hyperparameters:
#   n_estimators = 200      → number of boosting stages (trees)
#   learning_rate = 0.05    → shrinkage factor for each tree’s contribution
#   max_depth = 3           → maximum depth of each base tree (limits complexity)
#   random_state = 42       → seed for reproducibility
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

# Wrap preprocessing and model into a single pipeline for convenience.
# Calling clf.fit() will first apply the preprocessor (fit on train, transform),
# then train the gradient boosting model on the cleaned data.
# Calling clf.predict() / predict_proba() will automatically apply the same
# transformations before prediction.
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# =============================================================================
# 7. TRAIN ON THE FULL DEV SET
# =============================================================================
# The fit method learns the imputation values and one‑hot encoder categories
# from the training data, transforms X_train, and then trains the model.
clf.fit(X_train, y_train)

# =============================================================================
# 8. PREDICT ON THE TEST SET
# =============================================================================
# Hard class predictions (0 or 1)
y_pred = clf.predict(X_test)

# Predicted probabilities of survival (class 1)
# predict_proba returns a (n_samples, 2) array; we take the second column.
y_proba = clf.predict_proba(X_test)[:, 1]

# =============================================================================
# 9. FINAL EVALUATION (on the held‑out test set)
# =============================================================================
print("=== TEST SET PERFORMANCE ===")

# Accuracy = (TP + TN) / (TP + TN + FP + FN)   [Eq. 1]
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

# ROC‑AUC: area under the receiver operating characteristic curve.
# Measures the model's ability to rank positives above negatives.   [Eq. 2]
"""
AUC measures the entire two-dimensional area under this curve. 
An AUC of 1.0 means the model perfectly separates survivors from non-survivors. 
we got 0.8
"""
print("\nROC-AUC:")
print(roc_auc_score(y_test, y_proba))

# Classification report includes precision, recall, and F1-score.   [Eq. 3]
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix: rows = actual, columns = predicted   [Eq. 4]
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


"""
Classification Report also gave weighted avg which computed by
# =============================================================================
# 10. UNDERSTANDING WEIGHTED AVERAGE IN THE CLASSIFICATION REPORT
# =============================================================================
# The "weighted avg" row accounts for class imbalance. For each metric
# (precision, recall, f1‑score), it is calculated as:
#
#   Weighted Metric = (metric_0 * support_0 + metric_1 * support_1) / total_support
#
# Example using the F1‑scores from this run:
#   - F1 for class 0 (non‑survivors) ≈ 0.85  (support = 110)
#   - F1 for class 1 (survivors)    ≈ 0.73  (support =  69)
#   - Total support = 110 + 69 = 179
#
# Weighted F1 = (0.85 * 110 + 0.73 * 69) / 179
#             = (93.5 + 50.37) / 179
#             ≈ 143.87 / 179
#             ≈ 0.804
#
# Note: The report printed 0.81 because scikit‑learn keeps full internal
# precision (e.g., 0.8538 and 0.7351) before rounding. The formula is identical
# for precision and recall.
# =============================================================================
"""


"""
# SUPPORT --> number of true occurrences of each class

Class 0 (non‑survivors) has a support of 110 → there are 110 actual non‑survivors in the test set.

Class 1 (survivors) has a support of 69 → there are 69 actual survivors.

"""