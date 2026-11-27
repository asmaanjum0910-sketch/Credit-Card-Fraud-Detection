
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Perform stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create copies to preserve original data
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

# Initialize StandardScaler
scaler = StandardScaler()

# Fit scaler using training data only
X_train_scaled[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

# Transform testing data using the same scaler
X_test_scaled[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Display original values
print("\n--- ORIGINAL TRAINING FEATURES ---")
print(X_train[["Time", "Amount"]].head())

# Display scaled values
print("\n--- SCALED TRAINING FEATURES ---")
print(X_train_scaled[["Time", "Amount"]].head())

# Check scaled feature statistics
print("\n--- SCALED TRAINING MEAN ---")
print(X_train_scaled[["Time", "Amount"]].mean())

print("\n--- SCALED TRAINING STANDARD DEVIATION ---")
print(X_train_scaled[["Time", "Amount"]].std())

# Verify dataset dimensions
print("\n--- DATASET SHAPES ---")
print("Training:", X_train_scaled.shape)
print("Testing:", X_test_scaled.shape)

print("\nFeature scaling completed successfully!")
