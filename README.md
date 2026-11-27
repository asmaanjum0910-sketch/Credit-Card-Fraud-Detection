# Credit Card Fraud Detection Using Machine Learning

## 1. Project Overview

This project detects potentially fraudulent credit card transactions using machine learning classification algorithms.

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the cleaned dataset. The project focuses on identifying fraudulent transactions while balancing precision and recall.

A Streamlit web application allows users to enter transaction details, test sample transactions, and explore model performance.

## 2. Business Problem

Credit card fraud causes financial losses for customers and financial institutions.

The objective is to build a machine learning model that can:
- Identify potentially fraudulent transactions.
- Reduce missed fraudulent transactions.
- Minimize false fraud alerts.
- Provide useful evaluation metrics for imbalanced classification.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Joblib
- Streamlit
- Git and GitHub

## 4. Dataset

Source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymized transaction information.

| Attribute | Description |
|---|---|
| Time | Seconds elapsed between transactions |
| V1–V28 | Anonymized PCA-transformed features |
| Amount | Transaction amount |
| Class | Target variable: 0 = Legitimate, 1 = Fraud |

Original dataset: 284,807 transactions.

After duplicate removal: 283,726 transactions.

Fraudulent transactions after cleaning: 473.

## 5. Project Workflow

1. Data understanding
2. Data cleaning and duplicate removal
3. Exploratory data analysis
4. Feature and target separation
5. Stratified train-test splitting
6. Feature scaling
7. Logistic Regression implementation
8. Decision Tree implementation
9. Random Forest implementation
10. XGBoost implementation
11. Threshold tuning
12. Validation-based model comparison
13. Feature importance analysis
14. Hyperparameter tuning
15. Model saving and loading
16. Streamlit application development
17. Model evaluation and visualization

## 6. Machine Learning Algorithms

Four classification algorithms were implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The models were compared using accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC.

## 7. Original Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.52% | 5.62% | 87.37% | 0.11 |
| Decision Tree | 99.90% | 73% | 64% | 0.69 |
| Random Forest | 99.95% | 95% | 73% | 0.82 |
| XGBoost | 99.91% | 68% | 82% | 0.75 |

These figures represent the original 80:20 model comparison at the default classification threshold. They are not directly interchangeable with the later validation-based experiments.

## 8. Final XGBoost Model Evaluation

The saved XGBoost model was evaluated at a classification threshold of 0.50.

| Metric | Result |
|---|---:|
| Accuracy | 99.91% |
| Precision | 68.42% |
| Recall | 82.11% |
| F1 Score | 74.64% |
| ROC-AUC | 97.74% |
| PR-AUC | 81.88% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,615 | 36 |
| Actual Fraud | 17 | 78 |

The model correctly detected 78 of 95 fraudulent transactions in this evaluation.

## 9. Threshold Tuning

Threshold tuning was performed using a validation dataset.

The selected XGBoost threshold was 0.90 based on validation F1-score.

This threshold produced the following separate validation-workflow test results:

- Precision: approximately 96%
- Recall: approximately 75.79%
- F1-score: approximately 0.85
- False positives: 3
- Fraud transactions detected: 72 of 95

The threshold 0.90 results belong to a separate 60:20:20 validation experiment. The Streamlit dashboard currently displays the original model's default 0.50 threshold results.

## 10. Feature Importance

Feature importance was analyzed using Random Forest and XGBoost.

V14 was the most important feature in both models.

V1–V28 are anonymized PCA-transformed features, so their original business meanings cannot be inferred from this dataset.

Feature importance represents model-specific predictive contribution, not causation.

## 11. Streamlit Application

The application includes three major functionalities:

1. Manual transaction prediction.
2. Dataset-based transaction testing.
3. Model performance dashboard.

The dashboard displays:
- Accuracy, precision, recall and F1-score.
- ROC-AUC and PR-AUC.
- Confusion matrix.
- ROC curve.
- Precision-Recall curve.
- Test dataset class distribution.

Run the application:

```bash
streamlit run app.py
```

## 12. Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── data/
│   ├── creditcard.csv
│   ├── creditcard_cleaned.csv
│   └── test_samples.csv
│
├── models/
│   └── xgboost_fraud_model.pkl
│
├── notebooks/
│
├── reports/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── time_distribution.png
│   ├── correlation_heatmap.png
│   ├── amount_by_class.png
│   ├── model_comparison.csv
│   ├── feature_importance_comparison.csv
│   ├── xgboost_confusion_matrix.png
│   ├── xgboost_roc_curve.png
│   ├── xgboost_precision_recall_curve.png
│   └── xgboost_evaluation_metrics.csv
│
├── src/
│   ├── 01_data_understanding.py
│   ├── 02_data_cleaning.py
│   ├── 03_exploratory_data_analysis.py
│   ├── 04_data_preprocessing.py
│   ├── 05_train_test_split.py
│   ├── 06_feature_scaling.py
│   ├── 07_logistic_regression.py
│   ├── 08_decision_tree.py
│   ├── 09_random_forest.py
│   ├── 10_xgboost.py
│   ├── 11_threshold_tuning_xgboost.py
│   ├── 12_xgboost_validation.py
│   ├── 13_random_forest_validation.py
│   ├── 14_model_comparison.py
│   ├── 15_feature_importance.py
│   ├── 16_hyperparameter_tuning.py
│   ├── 17_xgboost_hyperparameter_tuning.py
│   ├── 18_save_best_model.py
│   ├── 19_create_test_samples.py
│   └── 20_model_evaluation.py
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 13. Limitations

- The dataset contains anonymized PCA features.
- Fraudulent transactions are extremely rare.
- Evaluation results are based on historical data.
- The test split was inspected during development and is not an untouched final benchmark.
- Model probabilities are not necessarily calibrated probabilities of real-world fraud.
- The model has not been validated for production financial decisions.

## 14. Future Improvements

- Build a FastAPI prediction service.
- Add Docker deployment.
- Implement model monitoring and drift detection.
- Explore SHAP explainability.
- Improve probability calibration.
- Evaluate on a genuinely untouched dataset.
- Integrate automated CI/CD using GitHub Actions.

## 15. Disclaimer

This project is developed for educational and portfolio purposes only. It is not intended for real-world financial decisions or production fraud prevention.

## 16. Author

Machine Learning Portfolio Project

**Skills Demonstrated:** Python, SQL concepts, Data Cleaning, EDA, Machine Learning, Imbalanced Classification, XGBoost, Hyperparameter Tuning, Model Evaluation, Streamlit and Git.