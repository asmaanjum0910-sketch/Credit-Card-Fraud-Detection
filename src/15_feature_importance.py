
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. CREATE REPORTS FOLDER
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop("Class", axis=1)
y = df["Class"]


# --------------------------------------------------
# 4. SPLIT DATA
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
# 5. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest model...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("Random Forest training completed!")


# --------------------------------------------------
# 6. TRAIN XGBOOST
# --------------------------------------------------

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

print("\nScale Pos Weight:", scale_pos_weight)

print("\nTraining XGBoost model...")

xgb_model = XGBClassifier(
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

xgb_model.fit(X_train, y_train)

print("XGBoost training completed!")


# --------------------------------------------------
# 7. EXTRACT FEATURE IMPORTANCE
# --------------------------------------------------

rf_importance = pd.DataFrame({
    "Feature": X.columns,
    "Random Forest Importance": rf_model.feature_importances_
})

xgb_importance = pd.DataFrame({
    "Feature": X.columns,
    "XGBoost Importance": xgb_model.feature_importances_
})


# --------------------------------------------------
# 8. MERGE FEATURE IMPORTANCE
# --------------------------------------------------

importance_df = pd.merge(
    rf_importance,
    xgb_importance,
    on="Feature"
)

importance_df = importance_df.sort_values(
    by="XGBoost Importance",
    ascending=False
)

print("\n--- TOP 15 IMPORTANT FEATURES ---")

print(
    importance_df.head(15).to_string(index=False)
)


# --------------------------------------------------
# 9. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

importance_df.to_csv(
    "reports/feature_importance_comparison.csv",
    index=False
)

print("\nFeature importance CSV saved successfully!")


# --------------------------------------------------
# 10. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_top = rf_importance.sort_values(
    by="Random Forest Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    rf_top["Feature"][::-1],
    rf_top["Random Forest Importance"][::-1]
)

plt.title("Random Forest - Top 15 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "reports/random_forest_feature_importance.png"
)

plt.show()


# --------------------------------------------------
# 11. XGBOOST FEATURE IMPORTANCE
# --------------------------------------------------

xgb_top = xgb_importance.sort_values(
    by="XGBoost Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    xgb_top["Feature"][::-1],
    xgb_top["XGBoost Importance"][::-1]
)

plt.title("XGBoost - Top 15 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "reports/xgboost_feature_importance.png"
)

plt.show()


print("\nAll feature importance reports generated successfully!")