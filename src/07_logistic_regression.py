
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# 1. Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")

# 2. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# 3. Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Scale Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# 5. Create Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

# 6. Train model
print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# 8. Evaluate model
print("\n--- LOGISTIC REGRESSION PERFORMANCE ---")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print(
    "PR-AUC (Average Precision):",
    average_precision_score(y_test, y_prob)
)
