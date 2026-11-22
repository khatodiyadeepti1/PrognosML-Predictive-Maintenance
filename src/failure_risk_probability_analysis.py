from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "failure_risk_classifier.pkl"
DATA_DIR = ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS"

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]
classes = list(model.classes_)

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    print("\n" + "=" * 50)
    print(f"PROBABILITY ANALYSIS: {fd}")
    print("=" * 50)

    df = pd.read_csv(
        DATA_DIR / f"test_{fd}_engineered.csv"
    )

    df = (
        df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
    )

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())

    probabilities = model.predict_proba(X)

    probability_df = pd.DataFrame(
        probabilities,
        columns=classes
    )

    print("\nAverage predicted probability:")
    print(probability_df.mean().round(4))

    print("\nMaximum predicted probability:")
    print(probability_df.max().round(4))

    print("\nPredicted class counts:")
    print(
        pd.Series(model.predict(X))
        .value_counts()
    )

    print("\nAverage probability by class:")
    for class_name in classes:
        print(
            f"{class_name}: "
            f"{probability_df[class_name].mean():.4f}"
        )

print("\nPROBABILITY ANALYSIS COMPLETED.")