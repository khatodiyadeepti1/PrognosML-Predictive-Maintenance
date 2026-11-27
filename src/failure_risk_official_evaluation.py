from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "failure_risk_classifier.pkl"

DATA_DIR = ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS"

RUL_DIR = ROOT / "data" / "processed" / "C-MAPSS"

OUTPUT_DIR = ROOT / "models" / "failure_risk_official_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["High", "Low", "Medium"]

# Same thresholds used during model development
def assign_risk(rul):
    if rul <= 15:
        return "High"
    elif rul <= 30:
        return "Medium"
    return "Low"


# --------------------------------------------------
# LOAD SAVED MODEL
# -------------------------------------------------

# --------------------------------------------------
# EVALUATE ALL FOUR DATASETS
# --------------------------------------------------

all_results = []
all_predictions = []

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\n{'='*45}")
    print(f"OFFICIAL EVALUATION: {fd}")
    print("="*45)

        # Load dataset-specific model
    MODEL_PATH = ROOT / "models" / f"failure_risk_classifier_{fd}.pkl"

    print(f"\nLoading model: {MODEL_PATH.name}")

    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    features = saved["features"]

    print("Model:", type(model).__name__)
    print("Model dataset:", saved.get("dataset"))
    print("Number of features:", len(features))
    print("Classes:", saved["classes"])

    test_path = DATA_DIR / f"test_{fd}_engineered.csv"
    rul_path = RUL_DIR / f"RUL_{fd}.csv"

    # Load test data
    test_df = pd.read_csv(test_path)

    # Load official RUL labels
    rul_df = pd.read_csv(rul_path, header=None)

    official_rul = pd.to_numeric(
        rul_df.iloc[:, 0],
        errors="coerce"
    ).dropna().to_numpy()

    # Select final observation for each engine
    test_df = test_df.sort_values(["unit_id", "cycle"])

    final_df = (
        test_df.groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    if len(final_df) != len(official_rul):
        raise ValueError(
            f"{fd}: Engine count ({len(final_df)}) does not "
            f"match official RUL count ({len(official_rul)})."
        )

    # Assign official RUL labels to final engine observations
    final_df["actual_RUL"] = official_rul

    # Actual risk categories
    y_true = final_df["actual_RUL"].apply(assign_risk)

    # Prepare model features
    X_test = final_df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_test = X_test.fillna(X_test.median())

    # Predict risk
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    print("Test engines:", len(final_df))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0
        )
    )

    # Save confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.xlabel("Predicted Risk")
    plt.ylabel("Actual Risk")
    plt.title(f"{fd} - Official Failure Risk Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{fd}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Save predictions
    predictions = pd.DataFrame({
        "dataset": fd,
        "unit_id": final_df["unit_id"],
        "actual_RUL": final_df["actual_RUL"],
        "actual_risk": y_true.values,
        "predicted_risk": y_pred
    })

    predictions.to_csv(
        OUTPUT_DIR / f"{fd}_predictions.csv",
        index=False
    )

    all_predictions.append(predictions)

    # Store metrics
    all_results.append({
        "Dataset": fd,
        "Test_Engines": len(final_df),
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_acc,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    })


# --------------------------------------------------
# SAVE COMBINED RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "official_evaluation_summary.csv",
    index=False
)

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_predictions.to_csv(
    OUTPUT_DIR / "all_official_predictions.csv",
    index=False
)

print("\n" + "="*50)
print("OFFICIAL FAILURE RISK EVALUATION COMPLETED!")
print("="*50)

print("\nFINAL RESULTS:")
print(results_df.to_string(index=False))

print("\nResults saved at:")
print(OUTPUT_DIR)
