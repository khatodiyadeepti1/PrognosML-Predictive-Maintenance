import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

analysis_results = []


# ==========================================
# 2. ANALYSE EACH DATASET
# ==========================================

for subset in SUBSETS:

    print("\n" + "=" * 55)
    print(f"RUL ERROR ANALYSIS: {subset}")
    print("=" * 55)

    file_path = (
        MODEL_DIR / f"official_rul_predictions_{subset}.csv"
    )

    if not file_path.exists():
        print("Prediction file missing:", file_path.name)
        continue

    df = pd.read_csv(file_path)

    actual = df["Actual_RUL"]
    predicted = df["Predicted_RUL"]

    # --------------------------------------
    # Calculate prediction errors
    # --------------------------------------

    df["Error"] = predicted - actual

    df["Absolute_Error"] = df["Error"].abs()

    # Positive error = RUL overprediction
    # Negative error = RUL underprediction

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mean_error = df["Error"].mean()

    overpredictions = (df["Error"] > 0).sum()
    underpredictions = (df["Error"] < 0).sum()
    exact_predictions = (df["Error"] == 0).sum()

    print("\nERROR SUMMARY")

    print(f"MAE: {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"Mean signed error: {mean_error:.2f} cycles")

    print("Overpredictions:", overpredictions)
    print("Underpredictions:", underpredictions)
    print("Exact predictions:", exact_predictions)

    # --------------------------------------
    # Analyse different RUL ranges
    # --------------------------------------

    bins = [-np.inf, 20, 50, 100, np.inf]

    labels = [
        "0-20",
        "21-50",
        "51-100",
        "Above 100"
    ]

    df["RUL_Range"] = pd.cut(
        df["Actual_RUL"],
        bins=bins,
        labels=labels
    )

    range_analysis = (
        df.groupby("RUL_Range", observed=False)
        .agg(
            Engine_Count=("Actual_RUL", "count"),
            MAE=("Absolute_Error", "mean"),
            Mean_Error=("Error", "mean")
        )
        .reset_index()
    )

    print("\nPERFORMANCE BY ACTUAL RUL RANGE")
    print(range_analysis.to_string(index=False))

    # --------------------------------------
    # Save detailed predictions
    # --------------------------------------

    df.to_csv(
        MODEL_DIR / f"rul_error_details_{subset}.csv",
        index=False
    )

    range_analysis.to_csv(
        MODEL_DIR / f"rul_range_analysis_{subset}.csv",
        index=False
    )

    # --------------------------------------
    # Actual vs predicted graph
    # --------------------------------------

    plt.figure(figsize=(8, 6))

    plt.scatter(
        actual,
        predicted,
        alpha=0.7
    )

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual RUL (cycles)")
    plt.ylabel("Predicted RUL (cycles)")
    plt.title(f"Official RUL Prediction Analysis - {subset}")

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / f"rul_error_scatter_{subset}.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Prediction error distribution
    # --------------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["Error"],
        bins=20,
        edgecolor="black"
    )

    plt.axvline(
        0,
        linestyle="--"
    )

    plt.xlabel("Prediction Error (cycles)")
    plt.ylabel("Number of Engines")
    plt.title(f"RUL Error Distribution - {subset}")

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / f"rul_error_distribution_{subset}.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Store summary
    # --------------------------------------

    analysis_results.append({
        "Dataset": subset,
        "MAE": mae,
        "RMSE": rmse,
        "Mean_Error": mean_error,
        "Overpredictions": overpredictions,
        "Underpredictions": underpredictions
    })


# ==========================================
# 3. FINAL COMPARISON
# ==========================================

summary_df = pd.DataFrame(analysis_results)

summary_df.to_csv(
    MODEL_DIR / "rul_error_analysis_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL RUL ERROR ANALYSIS")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nAll RUL error analysis completed!")