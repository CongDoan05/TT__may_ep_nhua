import random
import pandas as pd
from datetime import datetime, timedelta

# CONFIG
TOTAL_DATA = 10000
NORMAL_RATIO = 0.9

# START TIME
start_time = datetime.now()

# GENERATE NORMAL DATA

def generate_normal(timestamp):

    temperature = random.normalvariate(200, 3)

    # Correlation:
    # nhiệt tăng nhẹ -> vibration tăng nhẹ
    vibration = 0.2 + ((temperature - 190) / 100) \
                + random.normalvariate(0, 0.02)

    return {
        "timestamp": timestamp,

        "temperature": round(max(0, temperature), 2),

        "pressure": round(
            max(0, random.normalvariate(100, 5)), 2
        ),

        "cycle_time": round(
            max(0, random.normalvariate(25, 1.5)), 2
        ),

        "motor_speed": round(
            max(0, random.normalvariate(1200, 30)), 2
        ),

        "vibration": round(max(0, vibration), 2),

        "anomaly_type": "normal",

        "label": 0
    }

# ANOMALY 1 - OVERHEAT

def anomaly_overheat(timestamp):

    temperature = random.uniform(225, 245)

    vibration = 0.4 + ((temperature - 220) / 100)

    return {
        "timestamp": timestamp,

        "temperature": round(temperature, 2),

        "pressure": round(
            max(0, random.normalvariate(105, 5)), 2
        ),

        "cycle_time": round(
            max(0, random.normalvariate(26, 2)), 2
        ),

        "motor_speed": round(
            max(0, random.normalvariate(1250, 40)), 2
        ),

        "vibration": round(max(0, vibration), 2),

        "anomaly_type": "overheat",

        "label": 1
    }

# ANOMALY 2 - PRESSURE SPIKE

def anomaly_pressure(timestamp):

    pressure = random.uniform(150, 190)

    return {
        "timestamp": timestamp,

        "temperature": round(
            max(0, random.normalvariate(200, 3)), 2
        ),

        "pressure": round(pressure, 2),

        "cycle_time": round(
            max(0, random.normalvariate(27, 2)), 2
        ),

        "motor_speed": round(
            max(0, random.normalvariate(1220, 35)), 2
        ),

        "vibration": round(
            max(0, random.normalvariate(0.45, 0.03)), 2
        ),

        "anomaly_type": "pressure_spike",

        "label": 1
    }

# ANOMALY 3 - CYCLE DELAY

def anomaly_cycle_delay(timestamp):

    cycle_time = random.uniform(40, 60)

    return {
        "timestamp": timestamp,

        "temperature": round(
            max(0, random.normalvariate(205, 4)), 2
        ),

        "pressure": round(
            max(0, random.normalvariate(95, 5)), 2
        ),

        "cycle_time": round(cycle_time, 2),

        "motor_speed": round(
            max(0, random.normalvariate(1000, 50)), 2
        ),

        "vibration": round(
            max(0, random.normalvariate(0.55, 0.05)), 2
        ),

        "anomaly_type": "cycle_delay",

        "label": 1
    }

# CREATE DATASET

data = []

for i in range(TOTAL_DATA):

    # timestamp tăng mỗi 2 giây
    current_time = start_time + timedelta(seconds=i * 2)

    # 90% normal
    if random.random() < NORMAL_RATIO:

        row = generate_normal(current_time)

    # 10% anomaly
    else:

        anomaly_function = random.choice([
            anomaly_overheat,
            anomaly_pressure,
            anomaly_cycle_delay
        ])

        row = anomaly_function(current_time)

    data.append(row)

# CONVERT TO DATAFRAME

df = pd.DataFrame(data)

# SAVE FULL DATASET

df.to_csv("machine_data_full.csv", index=False)

# CREATE TRAIN DATASET (NORMAL ONLY)

train_df = df[df["label"] == 0]

train_df.to_csv("train_normal.csv", index=False)

# CREATE TEST DATASET

test_df = df.sample(frac=0.2, random_state=42)

test_df.to_csv("test_dataset.csv", index=False)

# DISPLAY RESULT

print("====================================")
print(" DATASET GENERATED SUCCESSFULLY ")
print("====================================")

print(f"\nTotal Data: {len(df)}")

print("\nLabel Distribution:")
print(df["label"].value_counts())

print("\nAnomaly Distribution:")
print(df["anomaly_type"].value_counts())

print("\nDataset Files Created:")
print("1. machine_data_full.csv")
print("2. train_normal.csv")
print("3. test_dataset.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe())