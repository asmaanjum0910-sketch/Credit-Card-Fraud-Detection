
import pandas as pd

from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Dataset loaded successfully!")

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

# Display dataset dimensions
print("\n--- DATA SPLIT SHAPES ---")

print("Original features:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

# Check training class distribution
print("\n--- TRAINING CLASS DISTRIBUTION ---")
print(y_train.value_counts())

# Check testing class distribution
print("\n--- TESTING CLASS DISTRIBUTION ---")
print(y_test.value_counts())

# Calculate fraud percentages
train_fraud_percentage = (y_train.sum() / len(y_train)) * 100

test_fraud_percentage = (y_test.sum() / len(y_test)) * 100

print("\n--- FRAUD PERCENTAGES ---")

print("Training fraud percentage:",
      round(train_fraud_percentage, 4), "%")

print("Testing fraud percentage:",
      round(test_fraud_percentage, 4), "%")

print("\nStratified train-test split completed!")
