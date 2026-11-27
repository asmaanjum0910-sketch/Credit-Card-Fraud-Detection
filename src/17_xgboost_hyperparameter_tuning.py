
import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier


# 1. Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 2. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]


# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# 4. Calculate class imbalance ratio
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nScale positive weight:", scale_pos_weight)


# 5. Create XGBoost model
xgb_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=1
)


# 6. Define hyperparameter search space
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0]
}


# 7. Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# 8. Randomized Search
random_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=param_grid,
    n_iter=5,
    scoring="average_precision",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=1
)


# 9. Train and tune
print("\nStarting XGBoost hyperparameter tuning...")

random_search.fit(X_train, y_train)

print("\nHyperparameter tuning completed!")


# 10. Best parameters
print("\n--- BEST PARAMETERS ---")
print(random_search.best_params_)

print("\nBest Cross-Validation PR-AUC:")
print(random_search.best_score_)


# 11. Evaluate best model
best_model = random_search.best_estimator_

y_prob = best_model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= 0.50).astype(int)


print("\n--- TUNED XGBOOST TEST PERFORMANCE ---")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("PR-AUC:", average_precision_score(y_test, y_prob))
