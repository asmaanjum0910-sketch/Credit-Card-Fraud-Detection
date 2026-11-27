
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


# 1. Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")


# 2. Prepare features and target
X = df.drop("Class", axis=1)
y = df["Class"]


# 3. Recreate original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Load saved model
model = joblib.load("models/xgboost_fraud_model.pkl")

print("Saved XGBoost model loaded successfully!")


# 5. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# 6. Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)


print("\n--- MODEL PERFORMANCE ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")


# 7. Classification report
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))


# 8. Create reports folder
os.makedirs("reports", exist_ok=True)


# 9. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig("reports/xgboost_confusion_matrix.png")
plt.close()


# 10. ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"XGBoost (AUC = {roc_auc:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig("reports/xgboost_roc_curve.png")
plt.close()


# 11. Precision-Recall curve
pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(7, 5))

plt.plot(
    pr_recall,
    pr_precision,
    label=f"XGBoost (PR-AUC = {pr_auc:.4f})"
)

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig("reports/xgboost_precision_recall_curve.png")
plt.close()


# 12. Save metrics to CSV
metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        pr_auc
    ]
})

metrics_df.to_csv(
    "reports/xgboost_evaluation_metrics.csv",
    index=False
)


print("\nEvaluation completed successfully!")

print("\nGenerated files:")
print("1. reports/xgboost_confusion_matrix.png")
print("2. reports/xgboost_roc_curve.png")
print("3. reports/xgboost_precision_recall_curve.png")
print("4. reports/xgboost_evaluation_metrics.csv")
