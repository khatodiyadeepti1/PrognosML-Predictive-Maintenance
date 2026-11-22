import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered"
    / "C-MAPSS"
)
LABEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "C-MAPSS"
)

MODEL_DIR = PROJECT_ROOT / "models"

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

results = []
all_predictions = []


# ==========================================
# 2. EVALUATE EACH OFFICIAL TEST SUBSET
# ==========================================

for subset in SUBSETS:

    print("\n" + "=" * 55)
    print(f"OFFICIAL TEST EVALUATION: {subset}")
    print("=" * 55)

    # --------------------------------------
    # Load test dataset
    # --------------------------------------

    test_files = list(
        DATA_DIR.rglob(f"*test*{subset}*.csv")
    )

    if not test_files:
        raise FileNotFoundError(
            f"Test dataset not found for {subset}"
        )

    test_df = pd.read_csv(test_files[0])

    print("Test dataset:", test_files[0].name)

    # --------------------------------------
    # Load official RUL labels
    # --------------------------------------

    rul_path = LABEL_DIR / f"RUL_{subset}.csv"
    
    if not rul_path.exists():
        raise FileNotFoundError(
            f"Official RUL labels not found: {rul_path}"
        )
    
    rul_df = pd.read_csv(rul_path)
    
    actual_rul = pd.to_numeric(
        rul_df.iloc[:, 0],
        errors="coerce"
    ).dropna().to_numpy()

    # --------------------------------------
    # Load trained model
    # --------------------------------------

    model_path = (
        MODEL_DIR / f"rul_random_forest_{subset}.pkl"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model missing: {model_path.name}"
        )

    saved_model = joblib.load(model_path)

    model = saved_model["model"]
    feature_columns = saved_model["features"]

    # --------------------------------------
    # Validate test dataset
    # --------------------------------------

    required_columns = ["unit_id", "cycle"]

    for col in required_columns:
        if col not in test_df.columns:
            raise ValueError(
                f"{col} missing in {subset} test dataset"
            )

    missing_features = [
        col for col in feature_columns
        if col not in test_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features in {subset}: "
            f"{missing_features}"
        )

    # --------------------------------------
    # Select final recorded cycle per engine
    # --------------------------------------

    final_rows = (
        test_df
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    if len(final_rows) != len(actual_rul):
        raise ValueError(
            f"{subset}: Engine count ({len(final_rows)}) "
            f"does not match RUL label count ({len(actual_rul)})."
        )

    # --------------------------------------
    # Prepare model input
    # --------------------------------------

    X_test = final_rows[feature_columns]

    # --------------------------------------
    # Predict RUL
    # --------------------------------------

    predictions = model.predict(X_test)

    # --------------------------------------
    # Evaluate predictions
    # --------------------------------------

    mae = mean_absolute_error(
        actual_rul,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_rul,
            predictions
        )
    )

    r2 = r2_score(
        actual_rul,
        predictions
    )

    print("\nOFFICIAL TEST RESULTS")
    print("Test engines:", len(final_rows))
    print(f"MAE  : {mae:.2f} cycles")
    print(f"RMSE : {rmse:.2f} cycles")
    print(f"R2   : {r2:.4f}")

    # --------------------------------------
    # Save individual predictions
    # --------------------------------------

    prediction_df = pd.DataFrame({
        "Dataset": subset,
        "Unit_ID": final_rows["unit_id"].to_numpy(),
        "Actual_RUL": actual_rul,
        "Predicted_RUL": predictions,
        "Absolute_Error": np.abs(
            actual_rul - predictions
        )
    })

    prediction_path = (
        MODEL_DIR / f"official_rul_predictions_{subset}.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    all_predictions.append(prediction_df)

    # --------------------------------------
    # Store evaluation metrics
    # --------------------------------------

    results.append({
        "Dataset": subset,
        "Test_Engines": len(final_rows),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        "Predictions saved:",
        prediction_path.name
    )


# ==========================================
# 3. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_path = (
    MODEL_DIR / "official_rul_evaluation_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "=" * 65)
print("FINAL OFFICIAL C-MAPSS TEST RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))


# ==========================================
# 4. SAVE ALL ENGINE PREDICTIONS
# ==========================================

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_path = (
    MODEL_DIR / "official_rul_all_predictions.csv"
)

combined_predictions.to_csv(
    combined_path,
    index=False
)

print("\nEvaluation results saved:", results_path)
print("Combined predictions saved:", combined_path)

print("\nOFFICIAL RUL EVALUATION COMPLETED!")