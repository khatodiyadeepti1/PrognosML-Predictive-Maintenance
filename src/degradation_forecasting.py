import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "feature_engineered" / "IMS_Bearing"
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["1st_test", "2nd_test", "3rd_test"]

FORECAST_HORIZON = 20

NEAR_ZERO_THRESHOLD = 0.005

CURRENT_ROLLING_WINDOW = 5
MOVING_AVERAGE_WINDOW = 5

# Selected based on previous model comparison
SELECTED_METHODS = {
    "1st_test": "moving_average",
    "2nd_test": "persistence",
    "3rd_test": "moving_average"
}


# ==========================================
# 2. PROCESS DATASET
# ==========================================

def process_dataset(dataset_name):

    print("\n" + "=" * 60)
    print(f"PROCESSING IMS {dataset_name.upper()}")
    print("=" * 60)

    # ==========================================
    # 3. LOAD DATASET
    # ==========================================

    files = list(
        DATA_DIR.glob(
            f"*{dataset_name}*engineered*.csv"
        )
    )

    if not files:
        print("Dataset not found:", dataset_name)
        return

    df = pd.read_csv(files[0])

    print("Dataset:", files[0].name)
    print("Shape:", df.shape)

    # ==========================================
    # 4. CHECK REQUIRED COLUMNS
    # ==========================================

    required_columns = [
        "recording",
        "channel",
        "rms"
    ]

    for col in required_columns:

        if col not in df.columns:
            raise ValueError(
                f"Required column missing: {col}"
            )

    # ==========================================
    # 5. PREPARE DEGRADATION SIGNAL
    # ==========================================

    trend_data = (
        df.groupby(
            ["recording", "channel"],
            as_index=False
        )["rms"].median()
    )

    selected_channel = sorted(
        trend_data["channel"].unique()
    )[0]

    channel_data = trend_data[
        trend_data["channel"] == selected_channel
    ].copy()

    channel_data = channel_data.sort_values(
        "recording"
    ).reset_index(drop=True)

    if len(channel_data) < MOVING_AVERAGE_WINDOW:
        raise ValueError(
            "Insufficient recordings for forecasting."
        )

    channel_data["time_index"] = np.arange(
        len(channel_data)
    )

    # ==========================================
    # 6. IDENTIFY SUSPICIOUS READINGS
    # ==========================================

    channel_data["potential_anomaly"] = (
        channel_data["rms"] < NEAR_ZERO_THRESHOLD
    )

    suspicious_count = int(
        channel_data["potential_anomaly"].sum()
    )

    print(
        "Potential anomaly readings:",
        suspicious_count
    )

    print(
        "Total retained recordings:",
        len(channel_data)
    )

    # All recordings are retained.

    # ==========================================
    # 7. BASELINE AND THRESHOLDS
    # ==========================================

    baseline_count = max(
        1,
        int(len(channel_data) * 0.10)
    )

    baseline = channel_data["rms"].iloc[
        :baseline_count
    ].median()

    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid RMS baseline.")

    warning_threshold = baseline * 1.5
    critical_threshold = baseline * 2.0

    print("\nBASELINE AND THRESHOLDS")

    print(
        "Baseline RMS:",
        round(float(baseline), 5)
    )

    print(
        "Warning threshold:",
        round(float(warning_threshold), 5)
    )

    print(
        "Critical threshold:",
        round(float(critical_threshold), 5)
    )

    # ==========================================
    # 8. CALCULATE SMOOTHED CURRENT RMS
    # ==========================================

    channel_data["current_rms_smoothed"] = (
        channel_data["rms"]
        .rolling(
            window=CURRENT_ROLLING_WINDOW,
            min_periods=1
        )
        .median()
    )

    current_rms = float(
        channel_data[
            "current_rms_smoothed"
        ].iloc[-1]
    )

    print(
        "\nSmoothed current RMS:",
        round(current_rms, 5)
    )

    # ==========================================
    # 9. SELECT FORECASTING METHOD
    # ==========================================

    selected_method = SELECTED_METHODS[
        dataset_name
    ]

    historical_values = channel_data[
        "rms"
    ].to_numpy()

    if selected_method == "moving_average":

        recent_average = np.mean(
            historical_values[
                -MOVING_AVERAGE_WINDOW:
            ]
        )

        future_predictions = np.full(
            FORECAST_HORIZON,
            recent_average
        )

    elif selected_method == "persistence":

        # Use smoothed RMS rather than the
        # potentially suspicious final raw reading.

        future_predictions = np.full(
            FORECAST_HORIZON,
            current_rms
        )

    else:

        raise ValueError(
            f"Unknown forecasting method: {selected_method}"
        )

    future_predictions = np.maximum(
        future_predictions,
        0
    )

    print("\nSELECTED FORECASTING MODEL")
    print("Method:", selected_method)

    # ==========================================
    # 10. FUTURE DEGRADATION FORECAST
    # ==========================================

    future_indices = np.arange(
        len(channel_data),
        len(channel_data) + FORECAST_HORIZON
    )

    forecast_df = pd.DataFrame({

        "future_recording_index":
            future_indices,

        "predicted_rms":
            future_predictions

    })

    forecast_df["condition"] = np.select(

        [
            forecast_df["predicted_rms"]
            >= critical_threshold,

            forecast_df["predicted_rms"]
            >= warning_threshold
        ],

        [
            "Critical",
            "Warning"
        ],

        default="Normal"
    )

    print("\nFUTURE DEGRADATION FORECAST")

    print(
        forecast_df.head(10).to_string(
            index=False
        )
    )

    # ==========================================
    # 11. CURRENT MACHINE CONDITION
    # ==========================================

    if current_rms >= critical_threshold:

        current_condition = "Critical"

    elif current_rms >= warning_threshold:

        current_condition = "Warning"

    else:

        current_condition = "Normal"

    print("\nCURRENT MACHINE CONDITION")

    print(
        "Latest observed RMS:",
        round(
            float(channel_data["rms"].iloc[-1]),
            5
        )
    )

    print(
        "Smoothed current RMS:",
        round(current_rms, 5)
    )

    print("Condition:", current_condition)

    # ==========================================
    # 12. VISUALIZATION
    # ==========================================

    plt.figure(figsize=(13, 7))

    plt.plot(
        channel_data["time_index"],
        channel_data["rms"],
        label="Observed RMS",
        alpha=0.6
    )

    plt.plot(
        future_indices,
        future_predictions,
        linestyle="--",
        label=f"Future forecast ({selected_method})"
    )

    plt.axhline(
        baseline,
        linestyle=":",
        label="Baseline RMS"
    )

    plt.axhline(
        warning_threshold,
        linestyle=":",
        label="Warning threshold"
    )

    plt.axhline(
        critical_threshold,
        linestyle=":",
        label="Critical threshold"
    )

    plt.xlabel("Recording Index")
    plt.ylabel("Vibration RMS")

    plt.title(
        f"IMS {dataset_name} - Degradation Forecast"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    graph_path = (
        MODEL_DIR /
        f"degradation_forecast_{dataset_name}.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()
    plt.close()

    # ==========================================
    # 13. SAVE FORECAST
    # ==========================================

    forecast_path = (
        MODEL_DIR /
        f"degradation_forecast_{dataset_name}.csv"
    )

    forecast_df.to_csv(
        forecast_path,
        index=False
    )

    # ==========================================
    # 14. SAVE MODEL CONFIGURATION
    # ==========================================

    model_path = (
        MODEL_DIR /
        f"degradation_model_{dataset_name}.pkl"
    )

    joblib.dump(
        {
            "method": selected_method,
            "selected_channel": selected_channel,
            "baseline_rms": baseline,
            "warning_threshold": warning_threshold,
            "critical_threshold": critical_threshold,
            "forecast_horizon": FORECAST_HORIZON,
            "moving_average_window": MOVING_AVERAGE_WINDOW,
            "current_rolling_window": CURRENT_ROLLING_WINDOW,
            "current_rms": current_rms,
            "current_condition": current_condition
        },
        model_path
    )

    # ==========================================
    # 15. SUMMARY
    # ==========================================

    print("\nSAVED FILES")

    print("Graph:", graph_path.name)
    print("Forecast:", forecast_path.name)
    print("Model configuration:", model_path.name)

    print(f"\nIMS {dataset_name} COMPLETED!")


# ==========================================
# 16. RUN ALL DATASETS
# ==========================================

if __name__ == "__main__":

    for dataset in DATASETS:

        process_dataset(dataset)

    print("\n" + "=" * 60)
    print("ALL IMS DEGRADATION FORECASTS COMPLETED!")
    print("=" * 60)