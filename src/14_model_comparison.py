
import pandas as pd
import matplotlib.pyplot as plt
import os


# --------------------------------------------------
# 1. CREATE REPORTS FOLDER
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)


# --------------------------------------------------
# 2. STORE ORIGINAL MODEL COMPARISON RESULTS
# --------------------------------------------------

results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy": [
        0.9752,
        0.9990,
        0.9995,
        0.9991
    ],

    "Precision": [
        0.0562,
        0.73,
        0.95,
        0.68
    ],

    "Recall": [
        0.8737,
        0.64,
        0.73,
        0.82
    ],

    "F1 Score": [
        0.11,
        0.69,
        0.82,
        0.75
    ],

    "ROC-AUC": [
        0.9658,
        0.8209,
        0.9391,
        0.9774
    ],

    "PR-AUC": [
        0.6719,
        0.4725,
        0.8012,
        0.8188
    ]
}


df = pd.DataFrame(results)


# --------------------------------------------------
# 3. DISPLAY MODEL COMPARISON
# --------------------------------------------------

print("\n--- MODEL COMPARISON ---")

print(df.to_string(index=False))


# --------------------------------------------------
# 4. SAVE RESULTS TO CSV
# --------------------------------------------------

df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")


# --------------------------------------------------
# 5. VISUALIZE PRECISION, RECALL AND F1
# --------------------------------------------------

metrics = ["Precision", "Recall", "F1 Score"]

df_plot = df.set_index("Model")[metrics]

df_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=20)
plt.ylim(0, 1)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "reports/model_performance_comparison.png"
)

plt.show()


# --------------------------------------------------
# 6. VISUALIZE ROC-AUC AND PR-AUC
# --------------------------------------------------

auc_metrics = ["ROC-AUC", "PR-AUC"]

df_auc = df.set_index("Model")[auc_metrics]

df_auc.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("ROC-AUC and PR-AUC Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=20)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    "reports/auc_comparison.png"
)

plt.show()


# --------------------------------------------------
# 7. IDENTIFY BEST MODEL FOR EACH METRIC
# --------------------------------------------------

print("\n--- BEST MODEL BY METRIC ---")

for metric in [
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "PR-AUC"
]:

    best_index = df[metric].idxmax()

    print(
        f"{metric}: "
        f"{df.loc[best_index, 'Model']} "
        f"({df.loc[best_index, metric]:.4f})"
    )


print("\nAll comparison reports generated successfully!")
