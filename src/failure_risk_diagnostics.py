from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS"

PRED_DIR = ROOT / "models" / "failure_risk_official_evaluation"

MODEL_PATH = ROOT / "models" / "failure_risk_classifier.pkl"

saved = joblib.load(MODEL_PATH)

print("MODEL CLASSES:", saved["classes"])

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    print("\n" + "=" * 50)
    print(f"DIAGNOSTICS: {fd}")
    print("=" * 50)

    # Training distribution
    train = pd.read_csv(
        TRAIN_DIR / f"train_{fd}_engineered.csv"
    )

    label_column = next(
        (
            col for col in ["risk_level", "risk_category"]
            if col in train.columns
        ),
        None
    )

    if label_column:
        print("\nTRAINING RISK DISTRIBUTION:")
        print(
            train[label_column]
            .value_counts()
            .to_string()
        )
    else:
        print("\nRisk label column not found.")
        print("Available columns:", train.columns.tolist())

    # Official test results
    predictions = pd.read_csv(
        PRED_DIR / f"{fd}_predictions.csv"
    )

    print("\nACTUAL TEST RISK DISTRIBUTION:")
    print(
        predictions["actual_risk"]
        .value_counts()
        .to_string()
    )

    print("\nPREDICTED TEST RISK DISTRIBUTION:")
    print(
        predictions["predicted_risk"]
        .value_counts()
        .to_string()
    )

    print("\nACTUAL VS PREDICTED:")
    print(
        pd.crosstab(
            predictions["actual_risk"],
            predictions["predicted_risk"]
        )
    )

print("\nDIAGNOSTICS COMPLETED.")