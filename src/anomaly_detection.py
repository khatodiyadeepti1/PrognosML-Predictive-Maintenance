# ============================================================
# MODEL 4: TREND-AWARE ANOMALY DETECTION
# Project: PrognosML
# Dataset: IMS Bearing Dataset
# ============================================================

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered"
    / "IMS_Bearing"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "anomaly_detection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "1st_test",
    "2nd_test",
    "3rd_test"
]

WINDOW_SIZES = [10, 20, 50, 100]

SELECTED_WINDOW = 20

CHANNEL_TO_ANALYSE = 1

BASELINE_FRACTION = 0.20

RANDOM_STATE = 42

NEAR_ZERO_THRESHOLD = 0.005

MAD_MULTIPLIER = 3.5

SUDDEN_INCREASE_PERCENT = 30

SUSTAINED_INCREASE_PERCENT = 15


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_ims_data(dataset_name):

    file_path = (
        INPUT_DIR
        / f"{dataset_name}_features_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    required_columns = [
        "recording",
        "channel",
        "rms"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    # Select channel 1.
    df = df[
        df["channel"] == CHANNEL_TO_ANALYSE
    ].copy()

    # Aggregate windows belonging to each recording.
    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    excluded_columns = {
        "channel",
        "window"
    }

    feature_columns = [
        col for col in numeric_columns
        if col not in excluded_columns
    ]

    data = (
        df.groupby("recording")[feature_columns]
        .median()
        .reset_index()
    )

    data = data.sort_values(
        "recording"
    ).reset_index(drop=True)

    data[feature_columns] = (
        data[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .bfill()
        .fillna(0)
    )

    data["recording_index"] = np.arange(
        len(data)
    )

    print(f"\nDataset: {dataset_name}")
    print("Recordings:", len(data))
    print("Features:", len(feature_columns))

    return data, feature_columns


# ============================================================
# 3. ADAPTIVE TREND BASELINE
# ============================================================

def calculate_trend_features(data, window_size):

    result = data.copy()

    # Use previous recordings only.
    previous_rms = result["rms"].shift(1)

    # Rolling median is more resistant to extreme spikes.
    result["rms_rolling_mean"] = (
        previous_rms
        .rolling(
            window=window_size,
            min_periods=5
        )
        .median()
    )

    # Rolling MAD: Median Absolute Deviation.
    rolling_mad = previous_rms.rolling(
        window=window_size,
        min_periods=5
    ).apply(
        lambda x: np.median(
            np.abs(x - np.median(x))
        ),
        raw=True
    )

    # Convert MAD to a robust standard-deviation estimate.
    robust_std = 1.4826 * rolling_mad

    # Use ordinary standard deviation if MAD is zero.
    rolling_std = previous_rms.rolling(
        window=window_size,
        min_periods=5
    ).std()

    result["rms_rolling_std"] = robust_std.where(
        robust_std > 1e-10,
        rolling_std
    )

    # Adaptive upper and lower limits.
    result["rms_upper_limit"] = (
        result["rms_rolling_mean"]
        + MAD_MULTIPLIER * result["rms_rolling_std"]
    )

    result["rms_lower_limit"] = (
        result["rms_rolling_mean"]
        - MAD_MULTIPLIER * result["rms_rolling_std"]
    ).clip(lower=0)

    # Detect unusually high vibration.
    result["high_rms_anomaly"] = (
        result["rms"]
        > result["rms_upper_limit"]
    )

    # Detect unusually low vibration.
    result["low_rms_anomaly"] = (
        result["rms"]
        < result["rms_lower_limit"]
    )

    # ========================================================
    # SUDDEN INCREASE DETECTION
    # ========================================================

    result["rms_change"] = result["rms"].diff()

    result["rms_percentage_change"] = (
        result["rms_change"]
        / result["rms"].shift(1).abs().replace(
            0,
            np.nan
        )
    ) * 100

    result["sudden_increase"] = (
        (result["rms_change"] > 0)
        & (
            result["rms_percentage_change"]
            >= SUDDEN_INCREASE_PERCENT
        )
        & result["high_rms_anomaly"]
    )

    # ========================================================
    # SUSTAINED DEGRADATION DETECTION
    # ========================================================

    recent_mean = (
        result["rms"]
        .rolling(10, min_periods=10)
        .mean()
    )

    previous_mean = (
        result["rms"]
        .shift(10)
        .rolling(10, min_periods=10)
        .mean()
    )

    result["degradation_percentage"] = (
        (recent_mean - previous_mean)
        / previous_mean.abs().replace(0, np.nan)
    ) * 100

    sustained_condition = (
        result["degradation_percentage"]
        >= SUSTAINED_INCREASE_PERCENT
    )

    # Require the condition to persist for 3 readings.
    result["sustained_degradation"] = (
        sustained_condition
        .rolling(3, min_periods=3)
        .sum()
        >= 3
    )

    # Preserve all near-zero readings and flag them.
    result["potential_anomaly"] = (
        result["rms"] < NEAR_ZERO_THRESHOLD
    )

    return result


# ============================================================
# 4. ISOLATION FOREST
# ============================================================

def train_isolation_forest(data, feature_columns):

    X = data[feature_columns].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    baseline_size = max(
        20,
        int(len(X) * BASELINE_FRACTION)
    )

    baseline_size = min(
        baseline_size,
        len(X)
    )

    baseline_data = X.iloc[:baseline_size]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Train using the initial baseline period.
    model.fit(baseline_data)

    # Calculate anomaly scores for the entire timeline.
    baseline_scores = model.decision_function(
        baseline_data
    )

    all_scores = model.decision_function(X)

    # Use the lower 1st percentile of baseline scores
    # as a conservative anomaly threshold.
    score_threshold = np.percentile(
        baseline_scores,
        1
    )

    result = data.copy()

    result["anomaly_score"] = all_scores

    result["isolation_anomaly"] = (
        all_scores < score_threshold
    )

    print("Isolation Forest trained.")
    print("Baseline recordings:", baseline_size)

    return (
        result,
        model,
        baseline_size,
        score_threshold
    )


# ============================================================
# 5. COMBINE DETECTION RESULTS
# ============================================================

def combine_anomalies(data):

    result = data.copy()

    # Main anomaly detection.
    result["is_anomaly"] = (
        result["high_rms_anomaly"]
        | result["isolation_anomaly"]
        | result["sudden_increase"]
        | result["sustained_degradation"]
    )

    # Identify upward degradation evidence.
    result["upward_anomaly"] = (
        result["high_rms_anomaly"]
        | result["sudden_increase"]
        | result["sustained_degradation"]
    )

    result["unusual_low_reading"] = (
        result["low_rms_anomaly"]
        | result["potential_anomaly"]
    )

    return result


# ============================================================
# 6. ANOMALY EVENT IDENTIFICATION
# ============================================================

def identify_anomaly_events(data):

    result = data.copy()

    result["event_group"] = (
        result["is_anomaly"]
        .ne(result["is_anomaly"].shift())
        .cumsum()
    )

    anomaly_data = result[
        result["is_anomaly"]
    ].copy()

    events = []

    baseline_count = max(
        1,
        int(len(result) * 0.10)
    )

    baseline_rms = result["rms"].iloc[
        :baseline_count
    ].median()

    for _, group in anomaly_data.groupby(
        "event_group"
    ):

        peak_rms = group["rms"].max()

        if baseline_rms > 0:

            increase_percentage = (
                (peak_rms - baseline_rms)
                / baseline_rms
            ) * 100

        else:
            increase_percentage = np.nan

        if increase_percentage >= 100:
            severity = "High"

        elif increase_percentage >= 50:
            severity = "Medium"

        else:
            severity = "Low"

        high_count = int(
            group["high_rms_anomaly"].sum()
        )

        sudden_count = int(
            group["sudden_increase"].sum()
        )

        degradation_count = int(
            group["sustained_degradation"].sum()
        )

        isolation_count = int(
            group["isolation_anomaly"].sum()
        )

        low_count = int(
            group["unusual_low_reading"].sum()
        )

        if sudden_count > 0:
            event_type = "Sudden Vibration Increase"

        elif degradation_count > 0:
            event_type = "Sustained Degradation"

        elif high_count > 0:
            event_type = "High Vibration"

        elif low_count > 0:
            event_type = "Unusual Low Reading"

        else:
            event_type = "Multivariate Anomaly"

        events.append({

            "start_recording": int(
                group["recording_index"].min()
            ),

            "end_recording": int(
                group["recording_index"].max()
            ),

            "duration": len(group),

            "event_type": event_type,

            "severity": severity,

            "peak_rms": peak_rms,

            "mean_rms": group["rms"].mean(),

            "baseline_rms": baseline_rms,

            "increase_percentage": increase_percentage,

            "high_rms_count": high_count,

            "sudden_increase_count": sudden_count,

            "sustained_degradation_count": degradation_count,

            "isolation_anomaly_count": isolation_count,

            "unusual_low_reading_count": low_count,

            "minimum_anomaly_score": (
                group["anomaly_score"].min()
            )

        })

    return pd.DataFrame(events)


# ============================================================
# 7. WINDOW COMPARISON
# ============================================================

def compare_windows(data, dataset_name):

    comparison_results = []

    for window_size in WINDOW_SIZES:

        window_data = calculate_trend_features(
            data,
            window_size
        )

        high_count = int(
            window_data["high_rms_anomaly"].sum()
        )

        sudden_count = int(
            window_data["sudden_increase"].sum()
        )

        degradation_count = int(
            window_data["sustained_degradation"].sum()
        )

        comparison_results.append({

            "dataset": dataset_name,

            "window_size": window_size,

            "high_anomaly_count": high_count,

            "sudden_increase_count": sudden_count,

            "sustained_degradation_count": degradation_count

        })

    return comparison_results


# ============================================================
# 8. VISUALIZATION
# ============================================================

def create_anomaly_plot(data, dataset_name):

    plt.figure(figsize=(16, 7))

    plt.plot(
        data["recording_index"],
        data["rms"],
        label="Observed RMS",
        linewidth=1
    )

    plt.plot(
        data["recording_index"],
        data["rms_rolling_mean"],
        label="Rolling RMS Median",
        linewidth=1.5
    )

    plt.plot(
        data["recording_index"],
        data["rms_upper_limit"],
        linestyle="--",
        label="Upper Trend Limit"
    )

    plt.plot(
        data["recording_index"],
        data["rms_lower_limit"],
        linestyle=":",
        label="Lower Trend Limit"
    )

    normal = data[
        ~data["is_anomaly"]
    ]

    anomalies = data[
        data["is_anomaly"]
    ]

    sudden = data[
        data["sudden_increase"]
    ]

    plt.scatter(
        normal["recording_index"],
        normal["rms"],
        label="Normal",
        s=10
    )

    plt.scatter(
        anomalies["recording_index"],
        anomalies["rms"],
        label="Anomalies",
        marker="x",
        s=25
    )

    plt.scatter(
        sudden["recording_index"],
        sudden["rms"],
        label="Sudden Increase",
        marker="^",
        s=55
    )

    plt.title(
        f"{dataset_name} - Trend-Aware Anomaly Timeline"
    )

    plt.xlabel("Recording Index")

    plt.ylabel("Vibration RMS")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"anomaly_timeline_{dataset_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print("Graph saved:", output_path.name)


# ============================================================
# 9. PROCESS ONE DATASET
# ============================================================

def process_dataset(dataset_name):

    print("\n" + "=" * 60)

    print("PROCESSING:", dataset_name)

    print("=" * 60)

    data, feature_columns = load_ims_data(
        dataset_name
    )

    # Compare different rolling windows.
    comparison_results = compare_windows(
        data,
        dataset_name
    )

    # Train Isolation Forest.
    (
        data,
        model,
        baseline_size,
        score_threshold
    ) = train_isolation_forest(
        data,
        feature_columns
    )

    # Calculate final trend features.
    data = calculate_trend_features(
        data,
        SELECTED_WINDOW
    )

    # Combine anomaly signals.
    data = combine_anomalies(data)

    # Group anomalies into events.
    events = identify_anomaly_events(data)

    # Save detailed recording-level results.
    data.to_csv(
        OUTPUT_DIR
        / f"anomaly_results_{dataset_name}.csv",
        index=False
    )

    # Save event report.
    events.to_csv(
        OUTPUT_DIR
        / f"anomaly_events_{dataset_name}.csv",
        index=False
    )

    # Save timeline.
    create_anomaly_plot(
        data,
        dataset_name
    )

    # Save trained model and metadata.
    model_bundle = {

        "model": model,

        "feature_columns": feature_columns,

        "baseline_size": baseline_size,

        "score_threshold": score_threshold,

        "selected_window": SELECTED_WINDOW,

        "dataset": dataset_name,

        "channel": CHANNEL_TO_ANALYSE

    }

    joblib.dump(
        model_bundle,
        OUTPUT_DIR
        / f"anomaly_model_{dataset_name}.pkl"
    )

    # Print summary.
    print("\nRESULTS")

    print("Total recordings:", len(data))

    print(
        "Detected anomalies:",
        int(data["is_anomaly"].sum())
    )

    print(
        "Anomaly percentage:",
        round(
            data["is_anomaly"].mean() * 100,
            2
        ),
        "%"
    )

    print("Anomaly events:", len(events))

    print(
        "High RMS anomalies:",
        int(data["high_rms_anomaly"].sum())
    )

    print(
        "Sudden increases:",
        int(data["sudden_increase"].sum())
    )

    print(
        "Sustained degradation readings:",
        int(data["sustained_degradation"].sum())
    )

    print(
        "Potential near-zero readings:",
        int(data["potential_anomaly"].sum())
    )

    return comparison_results


# ============================================================
# 10. MAIN
# ============================================================

def main():

    all_comparisons = []

    for dataset_name in DATASETS:

        comparisons = process_dataset(
            dataset_name
        )

        all_comparisons.extend(
            comparisons
        )

    comparison_df = pd.DataFrame(
        all_comparisons
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "window_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("TREND-AWARE ANOMALY DETECTION COMPLETED")

    print("=" * 60)

    print("\nWINDOW COMPARISON")

    print(
        comparison_df.to_string(index=False)
    )

    print("\nAll files saved in:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()