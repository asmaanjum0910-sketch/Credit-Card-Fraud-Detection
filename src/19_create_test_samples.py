
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")

# 2. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# 3. Recreate the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Combine test features and actual labels
test_data = X_test.reset_index(drop=True).copy()
test_data["Class"] = y_test.reset_index(drop=True)

# 5. Add transaction ID
test_data.insert(
    0,
    "Transaction_ID",
    range(1, len(test_data) + 1)
)

# 6. Save test samples
test_data.to_csv(
    "data/test_samples.csv",
    index=False
)

print("\nTest dataset created successfully!")
print("Test dataset shape:", test_data.shape)

print("\nClass distribution:")
print(test_data["Class"].value_counts())

print("\nSaved to: data/test_samples.csv")
