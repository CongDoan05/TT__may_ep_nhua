# ANOMALY DETECTION - ML ENGINEER
# Isolation Forest Training

import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# LOAD DATASET
print("Loading dataset...")

train_df = pd.read_csv("train_normal.csv")
test_df = pd.read_csv("test_dataset.csv")

# SELECT FEATURES

FEATURES = [
    "temperature",
    "pressure",
    "cycle_time",
    "motor_speed",
    "vibration"
]

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_test = test_df["label"]

# SCALE DATA

print("Scaling data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# TRAIN ISOLATION FOREST

print("Training Isolation Forest model...")

model = IsolationForest(
    n_estimators=100,
    contamination=0.1,
    random_state=42
)

model.fit(X_train_scaled)

# PREDICT

print("Predicting anomalies...")

predictions = model.predict(X_test_scaled)

# Isolation Forest:
# normal = 1
# anomaly = -1

# Convert:
# normal = 0
# anomaly = 1

y_pred = [1 if x == -1 else 0 for x in predictions]

# ANOMALY SCORE

anomaly_scores = model.decision_function(X_test_scaled)

test_df["prediction"] = y_pred

test_df["anomaly_score"] = anomaly_scores

# EVALUATION

print("\n====================================")
print(" MODEL EVALUATION ")
print("====================================")

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# SAVE MODEL

joblib.dump(model, "isolation_forest_model.pkl")

# SAVE SCALER

joblib.dump(scaler, "scaler.pkl")

# SAVE RESULT

test_df.to_csv("prediction_result.csv", index=False)

# DISPLAY SAMPLE RESULT

print("\n====================================")
print(" SAMPLE PREDICTIONS ")
print("====================================")

print(test_df[
    [
        "temperature",
        "pressure",
        "cycle_time",
        "prediction",
        "anomaly_score",
        "label"
    ]
].head(20))

# DONE

print("\n====================================")
print(" TRAINING COMPLETED ")
print("====================================")

print("\nGenerated Files:")
print("1. isolation_forest_model.pkl")
print("2. scaler.pkl")
print("3. prediction_result.csv")