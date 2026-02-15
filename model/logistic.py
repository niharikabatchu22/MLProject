import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

print("🔹 Starting Logistic Regression training...")

# Resolve base directory and dataset path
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

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
print("Feature scaling completed using StandardScaler")

# Initialize Logistic Regression model
model = LogisticRegression(max_iter=1000)
print("Logistic Regression model initialized")

# Train model
model.fit(X_train_scaled, y_train)
print("Logistic Regression model training completed")

# Save trained model and scaler
joblib.dump(model, os.path.join(BASE_DIR, "model", "logreg.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "model", "scaler.pkl"))
print("Logistic Regression model and scaler saved successfully")

print("Logistic Regression training pipeline finished successfully")
