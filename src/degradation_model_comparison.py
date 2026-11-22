import pandas as pd
import numpy as np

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
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["1st_test", "2nd_test", "3rd_test"]

FORECAST_HORIZON = 20

RECENT_WINDOW_PERCENT = 0.20
MIN_RECENT_RECORDINGS = 50
MAX_RECENT_RECORDINGS = 500

EVALUATION_START_PERCENT = 0.80

MOVING_AVERAGE_WINDOW = 5


# ==========================================
# 2. LOAD IMS DATASET
# ==========================================

def load_dataset(dataset_name):

    files = list(
        DATA_DIR.glob(
            f"*{dataset_name}*engineered*.csv"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"Dataset not found: {dataset_name}"
        )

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

    return channel_data["rms"].to_numpy()


# ==========================================
# 3. EVALUATE FORECASTING METHODS
# ==========================================

def evaluate_dataset(dataset_name):

    print("\n" + "=" * 65)
    print(f"MODEL COMPARISON: IMS {dataset_name.upper()}")
    print("=" * 65)

    values = load_dataset(dataset_name)

    total_recordings = len(values)

    evaluation_start = int(
        total_recordings * EVALUATION_START_PERCENT
    )

    predictions = []

    # ==========================================
    # 4. WALK-FORWARD EVALUATION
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

        future_indices = np.arange(
            start,
            end
        ).reshape(-1, 1)

        # ======================================
        # METHOD 1: LINEAR REGRESSION
        # ======================================

        model = LinearRegression()

        model.fit(
            training_indices,
            training_values
        )

        lr_predictions = model.predict(
            future_indices
        )

        lr_predictions = np.maximum(
            lr_predictions,
            0
        )

        # ======================================
        # METHOD 2: PERSISTENCE FORECAST
        # ======================================

        latest_value = historical_values[-1]

        persistence_predictions = np.full(
            len(future_indices),
            latest_value
        )

        # ======================================
        # METHOD 3: MOVING AVERAGE
        # ======================================

        recent_average = np.mean(
            historical_values[-MOVING_AVERAGE_WINDOW:]
        )

        moving_average_predictions = np.full(
            len(future_indices),
            recent_average
        )

        # ======================================
        # STORE RESULTS
        # ======================================

        for i, index in enumerate(
            range(start, end)
        ):

            predictions.append({

                "recording_index": index,

                "actual_rms": values[index],

                "linear_regression": lr_predictions[i],

                "persistence": persistence_predictions[i],

                "moving_average": moving_average_predictions[i]

            })

    results_df = pd.DataFrame(predictions)

    # ==========================================
    # 5. CALCULATE METRICS
    # ==========================================

    methods = [
        "linear_regression",
        "persistence",
        "moving_average"
    ]

    comparison_results = []

    actual = results_df["actual_rms"]

    for method in methods:

        predicted = results_df[method]

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        r2 = r2_score(
            actual,
            predicted
        )

        comparison_results.append({

            "dataset": dataset_name,

            "method": method,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        })

    comparison_df = pd.DataFrame(
        comparison_results
    )

    print("\nMODEL PERFORMANCE")

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # ==========================================
    # 6. SAVE COMPARISON RESULTS
    # ==========================================

    results_df.to_csv(
        MODEL_DIR /
        f"degradation_model_predictions_{dataset_name}.csv",
        index=False
    )

    return comparison_df


# ==========================================
# 7. RUN ALL THREE DATASETS
# ==========================================

if __name__ == "__main__":

    all_results = []

    for dataset in DATASETS:

        result = evaluate_dataset(dataset)

        all_results.append(result)

    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    summary_path = (
        MODEL_DIR /
        "degradation_model_comparison_summary.csv"
    )

    final_results.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        final_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSummary saved:", summary_path.name)

    print("\nMODEL COMPARISON COMPLETED!")