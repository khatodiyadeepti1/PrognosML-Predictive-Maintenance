import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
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

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

excluded_columns = {
    "unit_id",
    "cycle",
    "RUL",
    "risk_level",
    "risk_category",
    "risk_encoded"
}

results = []


# ==========================================
# 3. PROCESS EACH C-MAPSS SUBSET
# ==========================================

for subset in SUBSETS:

    print("\n" + "=" * 55)
    print(f"RUL PREDICTION: {subset}")
    print("=" * 55)

    # --------------------------------------
    # Load training dataset
    # --------------------------------------

    train_files = list(
        DATA_DIR.rglob(f"*train*{subset}*.csv")
    )

    if not train_files:
        print(f"Training file not found for {subset}. Skipping.")
        continue

    train_path = train_files[0]
    df = pd.read_csv(train_path)

    print("Dataset:", train_path.name)
    print("Shape:", df.shape)

    # --------------------------------------
    # Validate required columns
    # --------------------------------------

    required_columns = ["unit_id", "RUL"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("Missing columns:", missing_columns)
        continue

    df = df.dropna(subset=["RUL"]).copy()

    # --------------------------------------
    # Select input features
    # --------------------------------------

    feature_columns = [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in excluded_columns
    ]

    if not feature_columns:
        print("No usable numeric features found.")
        continue

    X = df[feature_columns]
    y = df["RUL"]
    groups = df["unit_id"]

    print("Input features:", len(feature_columns))

    # --------------------------------------
    # Split by engine
    # --------------------------------------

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

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Training engines:", groups.iloc[train_idx].nunique())
    print("Validation engines:", groups.iloc[val_idx].nunique())

    # --------------------------------------
    # Train Random Forest
    # --------------------------------------

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining model...")

    model.fit(X_train, y_train)

    # --------------------------------------
    # Evaluate model
    # --------------------------------------

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    print("\nMODEL RESULTS")
    print(f"MAE  : {mae:.2f} cycles")
    print(f"RMSE : {rmse:.2f} cycles")
    print(f"R2   : {r2:.4f}")

    results.append({
        "Dataset": subset,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Training_Rows": len(X_train),
        "Validation_Rows": len(X_val),
        "Features": len(feature_columns)
    })

    # --------------------------------------
    # Save model
    # --------------------------------------

    model_path = MODEL_DIR / f"rul_random_forest_{subset}.pkl"

    joblib.dump(
        {
            "model": model,
            "features": feature_columns,
            "dataset": subset
        },
        model_path
    )

    print("Model saved:", model_path.name)

    # --------------------------------------
    # Actual vs Predicted graph
    # --------------------------------------

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_val,
        predictions,
        alpha=0.4
    )

    min_value = min(
        y_val.min(),
        predictions.min()
    )

    max_value = max(
        y_val.max(),
        predictions.max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual RUL (cycles)")
    plt.ylabel("Predicted RUL (cycles)")
    plt.title(f"Actual vs Predicted RUL - {subset}")

    plt.tight_layout()

    graph_path = MODEL_DIR / f"rul_prediction_{subset}.png"

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.close()

    print("Graph saved:", graph_path.name)


# ==========================================
# 4. SAVE COMPARISON RESULTS
# ==========================================

if results:

    results_df = pd.DataFrame(results)

    results_path = MODEL_DIR / "rul_validation_results.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 55)
    print("FINAL RUL VALIDATION COMPARISON")
    print("=" * 55)

    print(
        results_df.to_string(index=False)
    )

    print("\nResults saved:", results_path)

else:
    print("\nNo datasets were successfully evaluated.")


print("\nRUL VALIDATION COMPLETED!")