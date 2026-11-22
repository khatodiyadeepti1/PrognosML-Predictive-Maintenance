import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "feature_engineered" / "C-MAPSS"
)

MODEL_DIR = PROJECT_ROOT / "models"

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


# ==========================================
# 2. ANALYSE VALIDATION DATA
# ==========================================

for subset in SUBSETS:

    print("\n" + "=" * 55)
    print(f"BIAS ANALYSIS: {subset}")
    print("=" * 55)

    files = list(DATA_DIR.rglob(f"*train*{subset}*.csv"))

    if not files:
        raise FileNotFoundError(f"Training data missing: {subset}")

    df = pd.read_csv(files[0])

    excluded = {
        "unit_id", "cycle", "RUL",
        "risk_level", "risk_category", "risk_encoded"
    }

    features = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in excluded
    ]

    X = df[features]
    y = df["RUL"]
    groups = df["unit_id"]

    # Reproduce original engine-wise split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # Load the corresponding saved model
    saved = joblib.load(
        MODEL_DIR / f"rul_random_forest_{subset}.pkl"
    )

    model = saved["model"]

    predictions = model.predict(X_val)

    # --------------------------------------
    # Calculate validation errors
    # --------------------------------------

    errors = predictions - y_val.to_numpy()

    bias = errors.mean()

    mae_original = mean_absolute_error(
        y_val, predictions
    )

    rmse_original = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    # Bias correction learned ONLY from validation data
    corrected_predictions = predictions - bias

    mae_corrected = mean_absolute_error(
        y_val, corrected_predictions
    )

    rmse_corrected = np.sqrt(
        mean_squared_error(y_val, corrected_predictions)
    )

    print(f"\nOriginal MAE: {mae_original:.2f}")
    print(f"Original RMSE: {rmse_original:.2f}")
    print(f"Validation bias: {bias:.2f} cycles")

    print("\nAfter bias correction:")
    print(f"Corrected MAE: {mae_corrected:.2f}")
    print(f"Corrected RMSE: {rmse_corrected:.2f}")

    # --------------------------------------
    # Save comparison
    # --------------------------------------

    result_df = pd.DataFrame({
        "Actual_RUL": y_val.to_numpy(),
        "Original_Prediction": predictions,
        "Corrected_Prediction": corrected_predictions,
        "Original_Error": errors,
        "Corrected_Error": corrected_predictions - y_val.to_numpy()
    })

    result_df.to_csv(
        MODEL_DIR / f"rul_bias_analysis_{subset}.csv",
        index=False
    )

    # --------------------------------------
    # Save summary
    # --------------------------------------

    summary = pd.DataFrame([{
        "Dataset": subset,
        "Original_MAE": mae_original,
        "Corrected_MAE": mae_corrected,
        "Original_RMSE": rmse_original,
        "Corrected_RMSE": rmse_corrected,
        "Validation_Bias": bias
    }])

    summary.to_csv(
        MODEL_DIR / f"rul_bias_summary_{subset}.csv",
        index=False
    )

    print("\nAnalysis saved successfully.")


print("\nALL FOUR DATASETS ANALYSED!")