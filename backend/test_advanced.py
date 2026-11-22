import pandas as pd
from pathlib import Path

from app.services.prediction_service import (
    predict_degradation,
    predict_anomalies,
    predict_fault_diagnosis
)

print("\n========== PROGNOSML ADVANCED MODEL TESTING ==========\n")


# ==================================================
# 1. DEGRADATION FORECASTING
# ==================================================

print("\n========== DEGRADATION FORECASTING ==========")

for dataset in ["1st_test", "2nd_test", "3rd_test"]:

    print(f"\nTesting {dataset}...")

    try:
        result = predict_degradation(dataset)

        print("Prediction successful!")
        print("Dataset:", result["dataset"])
        print("Method:", result["method"])
        print("Current RMS:", result["current_rms"])
        print("Forecast condition:", result["forecast_condition"])
        print("Forecast horizon:", result["forecast_horizon"])
        print("Forecast RMS:", result["forecast_rms"][:5])

    except Exception as error:
        print("ERROR:", repr(error))


# ==================================================
# 2. ANOMALY DETECTION
# ==================================================

print("\n========== ANOMALY DETECTION ==========")

for dataset in ["1st_test", "2nd_test", "3rd_test"]:

    print(f"\nTesting {dataset}...")

    try:
        result = predict_anomalies(dataset)

        print("Prediction successful!")
        print("Dataset:", result["dataset"])
        print("Latest recording:", result["latest_recording"])
        print("Total windows:", result["total_windows"])
        print("Anomalous windows:", result["anomaly_count"])
        print("Normal windows:", result["normal_count"])
        print("Anomaly detected:", result["anomaly_detected"])

    except Exception as error:
        print("ERROR:", repr(error))


# ==================================================
# 3. FAULT DIAGNOSIS
# ==================================================

print("\n========== FAULT DIAGNOSIS ==========")

try:

    project_root = Path(__file__).resolve().parents[1]

    data_path = (
        project_root
        / "data"
        / "processed"
        / "feature_engineered"
        / "CWRU"
        / "CWRU_engineered.csv"
    )

    df = pd.read_csv(data_path, usecols=["filename"])

    filename = str(df["filename"].dropna().iloc[0])

    print("\nTesting file:", filename)

    result = predict_fault_diagnosis(filename)

    print("Prediction successful!")
    print("Dataset:", result["dataset"])
    print("Filename:", result["filename"])
    print("Predicted fault:", result["predicted_fault"])
    print("Windows analyzed:", result["windows_analyzed"])

    print("\nFault probabilities:")

    for fault, probability in result["fault_probabilities"].items():
        print(f"{fault}: {probability * 100:.2f}%")

except Exception as error:
    print("ERROR:", repr(error))


print("\n========== ALL TESTS COMPLETED ==========")