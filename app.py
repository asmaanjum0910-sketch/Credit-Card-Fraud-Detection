

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split



# 1. Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# 2. Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_fraud_model.pkl")


model = load_model()


# 3. Application title
st.title("💳 Credit Card Fraud Detection System")

st.write(
    "Enter transaction details to predict whether a "
    "credit card transaction is legitimate or fraudulent."
)

st.warning(
    "Educational project only. This model is not validated "
    "for real-world financial decisions."
)


# 4. Input fields
st.subheader("Transaction Details")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=0.0
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0
    )

with col2:
    st.info(
        "The dataset contains 28 anonymized PCA features "
        "(V1 to V28). Enter values for all features below."
    )


# 5. PCA feature inputs
st.subheader("Anonymized Transaction Features")

features = {}

for i in range(1, 29):
    features[f"V{i}"] = st.number_input(
        f"V{i}",
        value=0.0,
        format="%.6f",
        key=f"V{i}"
    )


# 6. Prediction button
if st.button("Predict Transaction", type="primary"):

    input_data = pd.DataFrame([{
        "Time": time,
        **features,
        "Amount": amount
    }])

    # Ensure the original training feature order
    input_data = input_data[
        ["Time"] +
        [f"V{i}" for i in range(1, 29)] +
        ["Amount"]
    ]

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Potential Fraudulent Transaction")
    else:
        st.success("✅ Likely Legitimate Transaction")

    st.metric(
        "Estimated Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This probability is a model score, not a calibrated "
        "real-world fraud probability."
    )

# ==========================================
# DATASET-BASED TRANSACTION TESTING
# ==========================================

st.divider()

st.header("Test with Actual Dataset Transactions")

st.write(
    "Select a transaction from the held-out test dataset "
    "to compare the model prediction with its actual label."
)


@st.cache_data
def load_test_data():
    return pd.read_csv("data/test_samples.csv")


test_data = load_test_data()

transaction_id = st.selectbox(
    "Select Transaction ID",
    test_data["Transaction_ID"].tolist()
)


if st.button("Analyze Selected Transaction"):

    selected_transaction = test_data[
        test_data["Transaction_ID"] == transaction_id
    ]

    actual_class = int(selected_transaction["Class"].iloc[0])

    transaction_features = selected_transaction.drop(
        columns=["Transaction_ID", "Class"]
    )

    predicted_class = int(
        model.predict(transaction_features)[0]
    )

    fraud_probability = float(
        model.predict_proba(transaction_features)[0][1]
    )

    st.subheader("Transaction Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Actual Class", actual_class)

    with col2:
        st.metric("Predicted Class", predicted_class)

    st.metric(
        "Fraud Probability",
        f"{fraud_probability * 100:.2f}%"
    )

    if predicted_class == 1:
        st.error("Model Prediction: Potential Fraud")
    else:
        st.success("Model Prediction: Likely Legitimate")

    if predicted_class == actual_class:
        st.success("Prediction matches the actual dataset label.")
    else:
        st.warning("Prediction does not match the actual dataset label.")

    st.subheader("Transaction Details")

    st.dataframe(
        transaction_features,
        use_container_width=True
    )

# ==========================================
# MODEL PERFORMANCE DASHBOARD
# ==========================================

st.divider()

st.header("📊 Model Performance Dashboard")

st.write(
    "Evaluation results of the trained XGBoost model "
    "on the project's test dataset."
)


@st.cache_data
def calculate_model_metrics():

    df = pd.read_csv("data/creditcard_cleaned.csv")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    loaded_model = load_model()

    y_pred = loaded_model.predict(X_test)
    y_prob = loaded_model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob)
    }

    return y_test, y_pred, y_prob, metrics


y_test, y_pred, y_prob, metrics = calculate_model_metrics()


# 1. Metric cards
st.subheader("Model Evaluation Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
col2.metric("Precision", f"{metrics['Precision']:.2%}")
col3.metric("Recall", f"{metrics['Recall']:.2%}")

col4, col5, col6 = st.columns(3)

col4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")
col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.2%}")
col6.metric("PR-AUC", f"{metrics['PR-AUC']:.2%}")


# 2. Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")
ax.set_title("XGBoost Confusion Matrix")

st.pyplot(fig)
plt.close(fig)


# 3. ROC Curve
st.subheader("ROC Curve")

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {metrics['ROC-AUC']:.4f}"
)

ax.plot([0, 1], [0, 1], linestyle="--")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()

st.pyplot(fig)
plt.close(fig)


# 4. Precision-Recall Curve
st.subheader("Precision-Recall Curve")

pr_precision, pr_recall, thresholds = precision_recall_curve(
    y_test,
    y_prob
)

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    pr_recall,
    pr_precision,
    label=f"PR-AUC = {metrics['PR-AUC']:.4f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve")
ax.legend()

st.pyplot(fig)
plt.close(fig)


# 5. Class distribution
st.subheader("Test Dataset Class Distribution")

class_counts = pd.Series(y_test).value_counts().sort_index()

fig, ax = plt.subplots(figsize=(6, 4))

ax.bar(
    ["Legitimate", "Fraud"],
    class_counts.values
)

ax.set_ylabel("Number of Transactions")
ax.set_title("Legitimate vs Fraud Transactions")

st.pyplot(fig)
plt.close(fig)


st.success("Model performance dashboard loaded successfully!")
