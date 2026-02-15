import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

print("🔹 Starting KNN training...")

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

# Initialize KNN model
model = KNeighborsClassifier(n_neighbors=9)
print("KNN model initialized with n_neighbors=9")

# Train model
model.fit(X_train_scaled, y_train)
print("KNN model training completed")

# Save trained model and scaler
joblib.dump(model, os.path.join(BASE_DIR, "model", "knn.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "model", "scaler.pkl"))
print("KNN model and scaler saved successfully")

print("KNN training pipeline finished successfully")
