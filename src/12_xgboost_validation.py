
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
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

# 3. First split: 80% development, 20% test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Second split: 60% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=y_dev
)

print("\n--- DATA SPLIT ---")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 5. Calculate class imbalance ratio using training data only
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nScale Pos Weight:", scale_pos_weight)

# 6. Create XGBoost model
model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1
)

# 7. Train model
print("\nTraining XGBoost model...")
model.fit(X_train, y_train)

print("Model training completed!")

# 8. Get validation probabilities
val_prob = model.predict_proba(X_val)[:, 1]

# 9. Select best threshold using validation F1
#thresholds = np.arange(0.20, 0.91, 0.05)
thresholds = np.arange(0.90, 1.00, 0.01)

best_threshold = 0
best_f1 = 0

print("\n--- VALIDATION THRESHOLD COMPARISON ---")

for threshold in thresholds:

    val_pred = (val_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, val_pred, zero_division=0
    )

    recall = recall_score(
        y_val, val_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nSelected threshold:", best_threshold)
print("Best validation F1-score:", best_f1)

# 10. Final evaluation on untouched test data
test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (test_prob >= best_threshold).astype(int)

print("\n--- FINAL TEST PERFORMANCE ---")

print("Accuracy:", (test_pred == y_test).mean())

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))

print("ROC-AUC:", roc_auc_score(y_test, test_prob))

print(
    "PR-AUC:",
    average_precision_score(y_test, test_prob)
)
