
# Import required libraries
import pandas as pd
import numpy as np

# Define dataset path
DATA_PATH = "data/creditcard.csv"

# Load dataset
print("Loading Credit Card Fraud Detection Dataset...")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

# 1. Display dataset dimensions
print("\n--- DATASET SHAPE ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Display first five records
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# 3. Display column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 4. Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 5. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 7. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 8. Check target distribution
print("\n--- CLASS DISTRIBUTION ---")
print(df["Class"].value_counts())

# 9. Calculate fraud percentage
fraud_count = df["Class"].sum()
total_transactions = len(df)

fraud_percentage = (fraud_count / total_transactions) * 100

print("\n--- FRAUD ANALYSIS ---")
print("Total Transactions:", total_transactions)
print("Fraudulent Transactions:", fraud_count)
print("Fraud Percentage:", round(fraud_percentage, 4), "%")

# 10. Investigate duplicate records

print("\n--- DUPLICATE RECORD ANALYSIS ---")

# Get duplicate rows, including their first occurrences
duplicate_records = df[df.duplicated(keep=False)]

print("Total rows involved in duplicate groups:",
      len(duplicate_records))

# Class distribution among all rows in duplicate groups
print("\nClass distribution in duplicate groups:")
print(duplicate_records["Class"].value_counts())

# Class distribution among duplicate occurrences
# Excludes the first occurrence of each identical row
duplicate_occurrences = df[df.duplicated()]

print("\nClass distribution in duplicate occurrences:")
print(duplicate_occurrences["Class"].value_counts())

# Percentage of duplicate occurrences
print("\nDuplicate occurrence percentage:",
      round(len(duplicate_occurrences) / len(df) * 100, 4),
      "%")
