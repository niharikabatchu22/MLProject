import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

print("🔹 Starting Naive Bayes training...")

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

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
print("Feature scaling completed using StandardScaler")

# Train Naive Bayes model
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
print("Naive Bayes model training completed")

# Save trained model and scaler
joblib.dump(nb_model, os.path.join(BASE_DIR, "model", "naive_bayes.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "model", "scaler.pkl"))
print("Naive Bayes model and scaler saved successfully")

print("Naive Bayes training pipeline finished successfully")
