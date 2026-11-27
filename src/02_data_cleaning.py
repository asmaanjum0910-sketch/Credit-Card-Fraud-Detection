
import pandas as pd

# Load original dataset
DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH)

print("Original dataset loaded successfully!")

print("\nOriginal dataset shape:")
print(df.shape)

# Check duplicate count before removal
print("\nDuplicate records before cleaning:")
print(df.duplicated().sum())

# Remove exact duplicate rows
df_cleaned = df.drop_duplicates().copy()

# Check dataset shape after cleaning
print("\nCleaned dataset shape:")
print(df_cleaned.shape)

# Check duplicates after cleaning
print("\nDuplicate records after cleaning:")
print(df_cleaned.duplicated().sum())

# Check class distribution after cleaning
print("\nClass distribution after cleaning:")
print(df_cleaned["Class"].value_counts())

# Calculate fraud percentage
fraud_count = df_cleaned["Class"].sum()
total_count = len(df_cleaned)

fraud_percentage = (fraud_count / total_count) * 100

print("\nFraud percentage after cleaning:")
print(round(fraud_percentage, 4), "%")

# Save cleaned dataset
OUTPUT_PATH = "data/creditcard_cleaned.csv"

df_cleaned.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("File location:", OUTPUT_PATH)
