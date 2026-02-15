import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

print("🔹 Starting Decision Tree training...")

# Resolve base directory (MLProject)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "heart.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded successfully with shape: {df.shape}")

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Train-test split completed")

# Define model (same as notebook)
dt_model = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)
print("Decision Tree model initialized with max_depth=6")

# Train model
dt_model.fit(X_train, y_train)
print("Decision Tree model training completed")

# Save model
joblib.dump(dt_model, os.path.join(BASE_DIR, "model", "decision_tree.pkl"))
print("Decision Tree model saved as 'model/decision_tree.pkl'")

print("Decision Tree training pipeline finished successfully")
