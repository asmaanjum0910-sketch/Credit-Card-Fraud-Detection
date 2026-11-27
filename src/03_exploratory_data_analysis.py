
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

print("Cleaned dataset loaded successfully!")

# Set visualization style
sns.set_style("whitegrid")

# ---------------------------------
# 1. Class Distribution
# ---------------------------------

print("\nCreating class distribution chart...")

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Class")

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.savefig("reports/class_distribution.png")
plt.show()


# ---------------------------------
# 2. Transaction Amount Distribution
# ---------------------------------

print("\nCreating transaction amount distribution...")

plt.figure(figsize=(8, 5))

sns.histplot(df["Amount"], bins=50, kde=True)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.savefig("reports/amount_distribution.png")
plt.show()


# ---------------------------------
# 3. Transaction Time Distribution
# ---------------------------------

print("\nCreating transaction time distribution...")

plt.figure(figsize=(8, 5))

sns.histplot(df["Time"], bins=50, kde=True)

plt.title("Transaction Time Distribution")
plt.xlabel("Time (Seconds)")
plt.ylabel("Frequency")

plt.savefig("reports/time_distribution.png")
plt.show()


# ---------------------------------
# 4. Correlation Heatmap
# ---------------------------------

print("\nCreating correlation heatmap...")

plt.figure(figsize=(16, 12))

correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Feature Correlation Heatmap")

plt.savefig("reports/correlation_heatmap.png")
plt.show()


# ---------------------------------
# 5. Transaction Amount by Class
# ---------------------------------

print("\nComparing transaction amounts by class...")

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.title("Transaction Amount by Class")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.savefig("reports/amount_by_class.png")
plt.show()


print("\nEDA completed successfully!")
print("Charts saved inside the reports folder.")
