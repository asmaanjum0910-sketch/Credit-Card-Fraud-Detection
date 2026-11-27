
import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop("Class", axis=1)
y = df["Class"]


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. DEFINE RANDOM FOREST
# --------------------------------------------------

rf_model = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# --------------------------------------------------
# 5. DEFINE HYPERPARAMETER SEARCH SPACE
# --------------------------------------------------

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}


# --------------------------------------------------
# 6. DEFINE CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 7. RANDOMIZED SEARCH
# --------------------------------------------------

random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_grid,
    n_iter=5,
    scoring="average_precision",
    cv=StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    ),
    verbose=2,
    random_state=42,
    n_jobs=1
)


print("\nStarting Random Forest hyperparameter tuning...")

random_search.fit(X_train, y_train)

print("\nHyperparameter tuning completed!")


# --------------------------------------------------
# 8. DISPLAY BEST PARAMETERS
# --------------------------------------------------

print("\n--- BEST PARAMETERS ---")

print(random_search.best_params_)

print("\nBest Cross-Validation PR-AUC:")

print(random_search.best_score_)


# --------------------------------------------------
# 9. BEST MODEL
# --------------------------------------------------

best_rf_model = random_search.best_estimator_


# --------------------------------------------------
# 10. TEST EVALUATION
# --------------------------------------------------

test_probabilities = best_rf_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= 0.50
).astype(int)


print("\n--- TUNED RANDOM FOREST TEST PERFORMANCE ---")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, test_probabilities)
)

print(
    "PR-AUC:",
    average_precision_score(y_test, test_probabilities)
)
