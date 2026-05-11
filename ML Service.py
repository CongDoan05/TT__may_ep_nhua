from flask import Flask, request, jsonify
import pandas as pd
import joblib


# LOAD MODEL + SCALER
model = joblib.load("isolation_forest_model.pkl")
scaler = joblib.load("scaler.pkl")


# CREATE FLASK APP
app = Flask(__name__)


# FEATURE LIST
FEATURES = [
    "temperature",
    "pressure",
    "cycle_time",
    "motor_speed",
    "vibration"
]


# HOME ROUTE
@app.route("/")
def home():
    return "ML Anomaly Detection Service Running"


# PREDICT ROUTE
@app.route("/predict", methods=["POST"])
def predict():

    try:


        # GET JSON DATA


        data = request.json


        # VALIDATE INPUT


        for feature in FEATURES:

            if feature not in data:

                return jsonify({
                    "error": f"Missing feature: {feature}"
                }), 400


        # CONVERT TO DATAFRAME


        input_data = pd.DataFrame([{
            "temperature": float(data["temperature"]),
            "pressure": float(data["pressure"]),
            "cycle_time": float(data["cycle_time"]),
            "motor_speed": float(data["motor_speed"]),
            "vibration": float(data["vibration"])
        }])


        # SCALE DATA


        scaled_data = scaler.transform(input_data)


        # PREDICT


        prediction = model.predict(scaled_data)[0]

        anomaly_score = model.decision_function(scaled_data)[0]


        # CONVERT RESULT


        is_anomaly = True if prediction == -1 else False


        # RETURN RESPONSE


        return jsonify({
            "is_anomaly": is_anomaly,
            "anomaly_score": float(anomaly_score)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

# RUN SERVER

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )