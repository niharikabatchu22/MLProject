import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("🔹 Starting Random Forest training...")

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

# Initialize Random Forest model (regularized to avoid overfitting)
rf_model = RandomForestClassifier(
    n_estimators=80,
    max_depth=4,
    min_samples_split=20,
    min_samples_leaf=5,
    random_state=42
)
print("Random Forest model initialized with regularized hyperparameters")

# Train model
rf_model.fit(X_train, y_train)
print("Random Forest model training completed")

# Save trained model
joblib.dump(rf_model, os.path.join(BASE_DIR, "model", "random_forest.pkl"))
print("Random Forest model saved as 'model/random_forest.pkl'")

print("Random Forest training pipeline finished successfully")
