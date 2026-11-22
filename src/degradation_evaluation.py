import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "feature_engineered" / "IMS_Bearing"
)

MODEL_DIR = PROJECT_ROOT / "models"

DATASETS = ["1st_test", "2nd_test", "3rd_test"]

FORECAST_HORIZON = 20

RECENT_WINDOW_PERCENT = 0.20
MIN_RECENT_RECORDINGS = 50
MAX_RECENT_RECORDINGS = 500

EVALUATION_START_PERCENT = 0.80


# ==========================================
# 2. EVALUATE ONE DATASET
# ==========================================

def evaluate_dataset(dataset_name):

    print("\n" + "=" * 60)
    print(f"EVALUATING IMS {dataset_name.upper()}")
    print("=" * 60)

    files = list(
        DATA_DIR.glob(
            f"*{dataset_name}*engineered*.csv"
        )
    )

    if not files:
        print("Dataset not found:", dataset_name)
        return None

    df = pd.read_csv(files[0])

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

    values = channel_data["rms"].to_numpy()

    total_recordings = len(values)

    # Begin evaluation on the final 20%
    evaluation_start = int(
        total_recordings * EVALUATION_START_PERCENT
    )

    predictions = []

    # ==========================================
    # 3. WALK-FORWARD EVALUATION
    # ==========================================

    for start in range(
        evaluation_start,
        total_recordings,
        FORECAST_HORIZON
    ):

        end = min(
            start + FORECAST_HORIZON,
            total_recordings
        )

        # Only historical data is used for training
        historical_values = values[:start]

        recent_count = int(
            len(historical_values)
            * RECENT_WINDOW_PERCENT
        )

        recent_count = max(
            MIN_RECENT_RECORDINGS,
            recent_count
        )

        recent_count = min(
            MAX_RECENT_RECORDINGS,
            recent_count,
            len(historical_values)
        )

        training_values = historical_values[-recent_count:]

        training_indices = np.arange(
            start - recent_count,
            start
        ).reshape(-1, 1)

        actual_indices = np.arange(
            start,
            end
        )

        X_future = actual_indices.reshape(-1, 1)

        model = LinearRegression()

        model.fit(
            training_indices,
            training_values
        )

        predicted_values = model.predict(X_future)

        predicted_values = np.maximum(
            predicted_values,
            0
        )

        # Store predictions and actual values
        for i in range(len(actual_indices)):

            predictions.append({

                "recording_index": actual_indices[i],

                "actual_rms": values[actual_indices[i]],

                "predicted_rms": predicted_values[i]

            })

    # ==========================================
    # 4. CALCULATE EVALUATION METRICS
    # ==========================================

    results_df = pd.DataFrame(predictions)

    actual = results_df["actual_rms"]
    predicted = results_df["predicted_rms"]

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual,
        predicted
    )

    print("\nEVALUATION RESULTS")

    print("Evaluation recordings:", len(results_df))
    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2 Score:", round(r2, 6))

    # ==========================================
    # 5. SAVE PREDICTIONS
    # ==========================================

    prediction_path = (
        MODEL_DIR /
        f"degradation_evaluation_{dataset_name}.csv"
    )

    results_df.to_csv(
        prediction_path,
        index=False
    )

    # ==========================================
    # 6. VISUALIZE ACTUAL VS PREDICTED
    # ==========================================

    plt.figure(figsize=(13, 6))

    plt.plot(
        results_df["recording_index"],
        actual,
        label="Actual RMS"
    )

    plt.plot(
        results_df["recording_index"],
        predicted,
        linestyle="--",
        label="Predicted RMS"
    )

    plt.xlabel("Recording Index")
    plt.ylabel("Vibration RMS")

    plt.title(
        f"IMS {dataset_name} - Actual vs Predicted RMS"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    graph_path = (
        MODEL_DIR /
        f"degradation_evaluation_{dataset_name}.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()
    plt.close()

    print("\nSaved:", prediction_path.name)
    print("Saved:", graph_path.name)

    return {

        "dataset": dataset_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2

    }


# ==========================================
# 7. RUN ALL DATASETS
# ==========================================

if __name__ == "__main__":

    all_results = []

    for dataset in DATASETS:

        result = evaluate_dataset(dataset)

        if result is not None:
            all_results.append(result)

    results_df = pd.DataFrame(all_results)

    results_path = (
        MODEL_DIR /
        "degradation_evaluation_summary.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL DEGRADATION EVALUATION")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nSummary saved:", results_path.name)