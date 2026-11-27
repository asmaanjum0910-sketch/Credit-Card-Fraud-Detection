
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


# 1. Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 2. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]


# 3. Split dataset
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


# 5. Create original XGBoost model
best_model = XGBClassifier(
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


# 6. Train model
print("\nTraining final XGBoost model...")

best_model.fit(X_train, y_train)

print("Model training completed!")


# 7. Create models directory if it does not exist
os.makedirs("models", exist_ok=True)


# 8. Save trained model
model_path = "models/xgboost_fraud_model.pkl"

joblib.dump(best_model, model_path)

print("\nModel saved successfully!")
print("Saved location:", model_path)


# 9. Reload saved model
loaded_model = joblib.load(model_path)

print("\nSaved model loaded successfully!")


# 10. Test prediction
sample_predictions = loaded_model.predict(X_test.iloc[:5])

print("\nSample predictions:")
print(sample_predictions)

print("\nActual values:")
print(y_test.iloc[:5].values)

print("\nModel verification completed successfully!")
