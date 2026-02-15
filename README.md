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
| XGBoost (Ensemble) | **0.98** | **0.99** | **0.98** | **0.98** | **0.98** | **0.96** |

---

## Model Observations (Metric-Based Analysis)

| ML Model Name | Observation |
|--------------|-------------|
| Logistic Regression | Logistic Regression achieved an accuracy of **0.81** with a **high recall of 0.91**, indicating that it was effective in identifying patients with heart disease. However, its **precision of 0.76** and **MCC of 0.63** suggest a higher number of false positives compared to ensemble models. |
| Decision Tree | Decision Tree produced strong results with **0.92 accuracy**, **0.97 AUC**, and **0.93 F1-score**. The **MCC of 0.84** indicates good classification strength, though the model is more prone to overfitting without proper pruning. |
| KNN | KNN showed balanced performance with **0.85 accuracy**, **0.95 AUC**, and **0.86 F1-score**. Its performance depended heavily on feature scaling and the selection of the optimal number of neighbors (k). |
| Naive Bayes | Naive Bayes achieved **0.83 accuracy** and **0.84 F1-score** with relatively high recall (**0.88**). Despite its simplicity and efficiency, the independence assumption between features limited its overall performance (**MCC = 0.66**). |
| Random Forest (Ensemble) | Random Forest demonstrated strong and stable performance with **0.96 accuracy**, **0.99 AUC**, **0.96 F1-score**, and **0.91 MCC**. The ensemble approach reduced variance and improved generalization. |
| XGBoost (Ensemble) | XGBoost achieved the **best overall performance**, recording **0.98 accuracy**, **0.99 AUC**, **0.98 F1-score**, and **0.96 MCC**. The high precision and recall (**0.98 each**) show excellent balance, making it the most reliable model for heart disease prediction. |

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

---

## Conclusion

Based on the evaluation results, **XGBoost (Ensemble Model)** outperformed all other models across all metrics. This demonstrates the effectiveness of ensemble and boosting techniques for heart disease classification tasks.
