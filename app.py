import os
import joblib
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Heart Disease ML App",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown(
    "<h1 style='text-align: center;'>❤️ Heart Disease Classification Dashboard</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Evaluation of Pre-trained Models on Test Data</p>",
    unsafe_allow_html=True
)
st.divider()

# --------------------------------------------------
# Base directory
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------
# Load scaler (for scaled models only)
# --------------------------------------------------
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))

# --------------------------------------------------
# Model registry
# --------------------------------------------------
MODELS = {
    "Logistic Regression": ("model/logreg.pkl", True),
    "Decision Tree": ("model/decision_tree.pkl", False),
    "KNN": ("model/knn.pkl", True),
    "Naive Bayes": ("model/naive_bayes.pkl", True),
    "Random Forest": ("model/random_forest.pkl", False),
    "XGBoost": ("model/xgboost.pkl", False),
}

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("⚙️ Configuration")

model_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(MODELS.keys())
)

model_path, needs_scaling = MODELS[model_name]
model = joblib.load(os.path.join(BASE_DIR, model_path))

st.sidebar.info(
    "Upload a CSV file containing all feature columns and the target column.\n\n"
    "The uploaded file is treated as unseen test data."
)

# --------------------------------------------------
# Download sample test dataset (fixed, simple)
# --------------------------------------------------
st.subheader("📥 Download Sample Test Dataset")

full_df = pd.read_csv(os.path.join(BASE_DIR, "heart.csv"))
sample_df = full_df.sample(50, random_state=42)

st.download_button(
    label="⬇️ Download Sample Test CSV",
    data=sample_df.to_csv(index=False),
    file_name="sample_heart_test.csv",
    mime="text/csv"
)

st.divider()

# --------------------------------------------------
# Upload test dataset
# --------------------------------------------------
st.subheader("📤 Upload Test Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV file (must contain `target` column)",
    type=["csv"]
)

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)

    if "target" not in test_df.columns:
        st.error("❌ Uploaded CSV must contain a 'target' column")
    else:
        X_test = test_df.drop("target", axis=1)
        y_test = test_df["target"]

        # Apply same preprocessing as training
        if needs_scaling:
            X_test = scaler.transform(X_test)

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        # --------------------------------------------------
        # Metrics
        # --------------------------------------------------
        st.divider()
        st.subheader("📊 Model Evaluation Metrics")

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", round(accuracy_score(y_test, y_pred), 3))
        col2.metric("Precision", round(precision_score(y_test, y_pred), 3))
        col3.metric("Recall", round(recall_score(y_test, y_pred), 3))

        col4, col5, col6 = st.columns(3)
        col4.metric("F1 Score", round(f1_score(y_test, y_pred), 3))
        col5.metric("MCC", round(matthews_corrcoef(y_test, y_pred), 3))
        col6.metric(
            "AUC",
            round(roc_auc_score(y_test, y_prob), 3) if y_prob is not None else "N/A"
        )

        # --------------------------------------------------
        # Confusion Matrix
        # --------------------------------------------------
        st.divider()
        st.subheader("🧩 Confusion Matrix")

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
            ax=ax
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        st.pyplot(fig)
