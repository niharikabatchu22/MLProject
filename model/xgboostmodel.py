import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

print("🔹 Starting XGBoost training...")

# Resolve base directory (MLProject)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "heart.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded successfully with shape: {df.shape}")

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split (same as notebook)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Train-test split completed")

# Initialize XGBoost model (regularized to avoid overfitting)
xgb_model = XGBClassifier(
    n_estimators=80,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=0.5,
    reg_lambda=1.0,
    eval_metric="logloss",
    random_state=42
)
print("XGBoost model initialized with regularized hyperparameters")

# Train model
xgb_model.fit(X_train, y_train)
print("XGBoost model training completed")

# Save trained model
joblib.dump(xgb_model, os.path.join(BASE_DIR, "model", "xgboost.pkl"))
print("XGBoost model saved as 'model/xgboost.pkl'")

print("XGBoost training pipeline finished successfully")
