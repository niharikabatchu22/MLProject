# Heart Disease Classification using Machine Learning

## Problem Statement

Heart disease is one of the major causes of health complications worldwide.
Early detection of heart disease can help in timely medical intervention and
reduce the risk of severe outcomes.

The objective of this project is to build and compare multiple machine learning
classification models to predict whether a person has heart disease based on
medical and clinical attributes. The performance of each model is evaluated
using standard classification metrics.

---

## Dataset Description

The dataset used in this project is the **Heart Disease Dataset**, obtained from
a publicly available source.

Dataset details:
- Problem type: Binary classification
- Target column: `target`
  - `0` indicates no heart disease
  - `1` indicates presence of heart disease
- Number of records: More than **500**
- Number of features: **13**
- Features include age, gender, chest pain type, resting blood pressure,
  cholesterol level, fasting blood sugar, ECG results, maximum heart rate,
  and other clinical parameters.

The same dataset was used across all models to ensure consistency in evaluation.

---

## Models Used and Evaluation Metrics

The following machine learning models were implemented and evaluated:

- Logistic Regression  
- Decision Tree Classifier  
- K-Nearest Neighbors (KNN)  
- Naive Bayes (Gaussian)  
- Random Forest (Ensemble Model)  
- XGBoost (Ensemble Model)

Each model was evaluated using the following metrics:
- Accuracy
- AUC (Area Under the ROC Curve)
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

## Model Performance Comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|--------------|----------|-----|-----------|--------|----------|-----|
| Logistic Regression | 0.81 | 0.93 | 0.76 | 0.91 | 0.83 | 0.63 |
| Decision Tree | 0.92 | 0.97 | 0.91 | 0.94 | 0.93 | 0.84 |
| KNN | 0.85 | 0.95 | 0.83 | 0.90 | 0.86 | 0.71 |
| Naive Bayes | 0.83 | 0.90 | 0.81 | 0.88 | 0.84 | 0.66 |
| Random Forest (Ensemble) | 0.96 | 0.99 | 0.94 | 0.97 | 0.96 | 0.91 |
| XGBoost (Ensemble) | 0.98 | 0.99 | 0.98 | 0.98 | 0.98 | 0.96 |

---

## Model Observations

| ML Model Name | Observation |
|--------------|-------------|
| Logistic Regression | Provided a strong baseline performance with high recall, making it effective in identifying heart disease cases. |
| Decision Tree | Achieved good accuracy and interpretability, but required depth control to avoid overfitting. |
| KNN | Showed balanced performance but was sensitive to feature scaling and the choice of neighbors. |
| Naive Bayes | Simple and efficient model with reasonable performance despite its feature independence assumption. |
| Random Forest (Ensemble) | Demonstrated strong and stable performance by combining multiple decision trees and reducing variance. |
| XGBoost (Ensemble) | Achieved the best overall performance due to boosting and effective regularization. |

---

## Step 6: Deployment on Streamlit Community Cloud

The trained machine learning models were deployed using **Streamlit Community Cloud**.

Deployment steps:
1. Created a public GitHub repository for the project
2. Added all required files including `app.py`, `model/` folder, `requirements.txt`, and `README.md`
3. Logged in to Streamlit Community Cloud using GitHub
4. Selected the repository and `app.py` file
5. Deployed the application

The deployed application allows users to upload a test dataset, select a model,
view evaluation metrics, and visualize the confusion matrix.
