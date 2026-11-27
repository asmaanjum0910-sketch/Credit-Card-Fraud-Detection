
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Cleaned dataset loaded successfully!")

# Separate input features (X)
X = df.drop("Class", axis=1)

# Separate target variable (y)
y = df["Class"]

# Display feature information
print("\n--- FEATURES (X) ---")
print("Number of rows:", X.shape[0])
print("Number of columns:", X.shape[1])
print(X.head())

# Display target information
print("\n--- TARGET (y) ---")
print("Number of rows:", y.shape[0])
print(y.head())

# Check target distribution
print("\n--- TARGET DISTRIBUTION ---")
print(y.value_counts())

print("\nFeature and target separation completed!")
