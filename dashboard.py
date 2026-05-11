import requests
import random
import time

TOKEN = "UH3eQ9NMxUBQMuqmn8qi"

URL = f"http://tb-dev.imespro.ai:58090/api/v1/{TOKEN}/telemetry"

while True:

    data = {
        "temperature": random.randint(190, 250),
        "pressure": random.randint(90, 180),
        "cycle_time": random.randint(20, 60),
        "motor_speed": random.randint(1000, 1300),
        "vibration": round(random.uniform(0.2, 3.0), 2)
    }

    try:

        response = requests.post(
            URL,
            json=data,
            timeout=5
        )

        print("Status:", response.status_code)
        print("Sent:", data)

    except Exception as e:

        print("Error:", e)

    time.sleep(3)