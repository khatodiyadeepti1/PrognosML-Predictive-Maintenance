import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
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

all_results = []
all_class_results = []


# ==========================================
# 2. FEATURE CONFIGURATION
# ==========================================

excluded_columns = {
    "unit_id",
    "cycle",
    "RUL",
    "risk_level",
    "risk_category",
    "risk_encoded"
}


# ==========================================
# 3. PROCESS ALL FOUR DATASETS
# ==========================================

for subset in SUBSETS:

    print("\n")
    print("=" * 65)
    print(f"FAILURE RISK ASSESSMENT: {subset}")
    print("=" * 65)

    # --------------------------------------
    # LOAD DATASET
    # --------------------------------------

    train_files = list(
        DATA_DIR.rglob(f"*train*{subset}*.csv")
    )

    if not train_files:
        raise FileNotFoundError(
            f"Training dataset not found for {subset}"
        )

    train_path = train_files[0]

    df = pd.read_csv(train_path)

    print("Dataset loaded:", train_path.name)
    print("Dataset shape:", df.shape)

    # --------------------------------------
    # CHECK REQUIRED COLUMNS
    # --------------------------------------

    required_columns = [
        "unit_id",
        "RUL",
        "risk_category"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Missing column: {col} in {subset}"
            )

    df = df.dropna(
        subset=["unit_id", "RUL", "risk_category"]
    ).copy()

    # --------------------------------------
    # VERIFY RISK LABELS
    # --------------------------------------

    # High   : RUL <= 15
    # Medium : 15 < RUL <= 30
    # Low    : RUL > 30

    expected_risk = np.select(
        [
            df["RUL"] <= 15,
            (df["RUL"] > 15) & (df["RUL"] <= 30),
            df["RUL"] > 30
        ],
        [
            "High",
            "Medium",
            "Low"
        ],
        default="Unknown"
    )

    mismatch_count = (
        df["risk_category"].astype(str).to_numpy()
        != expected_risk
    ).sum()

    if mismatch_count > 0:
        raise ValueError(
            f"{subset}: {mismatch_count} risk labels do not "
            "match the specified RUL thresholds. "
            "Check the feature engineering labels before training."
        )

    y = df["risk_category"].astype(str)

    print("\nRisk category distribution:")
    print(y.value_counts())

    # --------------------------------------
    # SELECT FEATURES
    # --------------------------------------

    feature_columns = [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError(
            f"No numeric features available for {subset}"
        )

    X = df[feature_columns]

    groups = df["unit_id"]

    print("\nNumber of input features:", len(feature_columns))

    # --------------------------------------
    # ENGINE-WISE TRAIN VALIDATION SPLIT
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

    print("\nTraining rows:", len(X_train))
    print("Validation rows:", len(X_val))

    print(
        "Training engines:",
        groups.iloc[train_idx].nunique()
    )

    print(
        "Validation engines:",
        groups.iloc[val_idx].nunique()
    )

    # --------------------------------------
    # CHECK CLASS AVAILABILITY
    # --------------------------------------

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nValidation class distribution:")
    print(y_val.value_counts())

    missing_classes = (
        set(y_val.unique()) - set(y_train.unique())
    )

    if missing_classes:
        raise ValueError(
            f"{subset}: Classes {missing_classes} "
            "are present in validation but missing in training."
        )

    # --------------------------------------
    # TRAIN RANDOM FOREST
    # --------------------------------------

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Failure Risk Model...")

    model.fit(X_train, y_train)

    # --------------------------------------
    # PREDICTIONS
    # --------------------------------------

    predictions = model.predict(X_val)

    # --------------------------------------
    # OVERALL EVALUATION
    # --------------------------------------

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n========== FAILURE RISK RESULTS ==========")

    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced_accuracy:.4f}")
    print(f"Macro F1          : {macro_f1:.4f}")
    print(f"Weighted F1       : {weighted_f1:.4f}")

    # --------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------

    report = classification_report(
        y_val,
        predictions,
        labels=model.classes_,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_val,
            predictions,
            labels=model.classes_,
            zero_division=0
        )
    )

    # --------------------------------------
    # HIGH-RISK EVALUATION
    # --------------------------------------

    if "High" in model.classes_:

        high_precision = precision_score(
            y_val,
            predictions,
            labels=["High"],
            average="micro",
            zero_division=0
        )

        high_recall = recall_score(
            y_val,
            predictions,
            labels=["High"],
            average="micro",
            zero_division=0
        )

    else:
        high_precision = np.nan
        high_recall = np.nan

    print("\nHIGH-RISK PERFORMANCE")
    print(f"Precision: {high_precision:.4f}")
    print(f"Recall   : {high_recall:.4f}")

    # --------------------------------------
    # SAVE DATASET-SPECIFIC MODEL
    # --------------------------------------

    model_path = MODEL_DIR / f"failure_risk_classifier_{subset}.pkl"

    joblib.dump(
        {
            "model": model,
            "features": feature_columns,
            "classes": model.classes_,
            "dataset": subset
        },
        model_path
    )

    print(f"\nModel saved: {model_path.name}")