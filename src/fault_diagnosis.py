from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed" /
    "feature_engineered" / "CWRU" /
    "CWRU_engineered.csv"
)

OUTPUT_DIR = ROOT / "models" / "fault_diagnosis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CLASS_NAMES = [
    "Normal",
    "Inner_Race",
    "Outer_Race",
    "Ball"
]

# Metadata and target columns are not used as model features.
EXCLUDED_COLUMNS = [
    "filename",
    "dataset_folder",
    "channel",
    "window",
    "sampling_frequency",
    "rpm",
    "label",
    "fault_encoded",
    "fault_size"
]


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    print("\nLoading CWRU dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("Unique source files:", df["filename"].nunique())

    print("\nClass distribution:")
    print(df["label"].value_counts())

    return df


# =========================================================
# PREPARE FEATURES AND TARGET
# =========================================================

def prepare_data(df):

    print("\nPreparing features...")

    y = df["fault_encoded"].astype(int)

    groups = df["filename"]

    feature_columns = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    # Fill missing values using feature medians.
    X = X.fillna(X.median())

    print("Number of features:", len(feature_columns))
    print("Feature names:", feature_columns)

    return X, y, groups, feature_columns


# =========================================================
# GROUPED AND STRATIFIED TRAIN-TEST SPLIT
# =========================================================

def split_data(X, y, groups):

    print("\nCreating grouped stratified split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError("Source-file leakage detected!")

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("Training source files:", len(train_groups))
    print("Testing source files:", len(test_groups))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test


# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate_model(
    model,
    model_name,
    X_test,
    y_test,
    model_path,
    feature_columns
):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    print(f"\n{'=' * 55}")
    print(f"{model_name} RESULTS")
    print(f"{'=' * 55}")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1-score:    {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nClassification Report:")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

    # Save confusion matrix.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2, 3]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"CWRU Fault Diagnosis - {model_name}")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name.lower()}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Save predictions.
    prediction_df = pd.DataFrame({
        "actual_label": y_test.map(
            dict(enumerate(CLASS_NAMES))
        ).values,
        "predicted_label": [
            CLASS_NAMES[int(value)]
            for value in predictions
        ]
    })

    prediction_df.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_predictions.csv",
        index=False
    )

    # Save model and feature information.
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "class_names": CLASS_NAMES
        },
        model_path
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def save_feature_importance(model, feature_columns, model_name):

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_feature_importance.csv",
        index=False
    )

    top_features = importance.head(15).sort_values(
        "importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.xlabel("Feature Importance")
    plt.title(f"Top 15 Features - {model_name}")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name.lower()}_feature_importance.png",
        dpi=300
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    df = load_data()

    X, y, groups, feature_columns = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(
        X, y, groups
    )

    results = []

    # -----------------------------------------------------
    # MODEL 1: RANDOM FOREST
    # -----------------------------------------------------

    print("\nTraining Random Forest...")

    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    rf_result = evaluate_model(
        rf_model,
        "Random_Forest",
        X_test,
        y_test,
        OUTPUT_DIR / "cwru_random_forest.pkl",
        feature_columns
    )

    save_feature_importance(
        rf_model,
        feature_columns,
        "Random_Forest"
    )

    results.append(rf_result)

    # -----------------------------------------------------
    # MODEL 2: XGBOOST
    # -----------------------------------------------------

    print("\nTraining XGBoost...")

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )

    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )

    xgb_result = evaluate_model(
        xgb_model,
        "XGBoost",
        X_test,
        y_test,
        OUTPUT_DIR / "cwru_xgboost.pkl",
        feature_columns
    )

    save_feature_importance(
        xgb_model,
        feature_columns,
        "XGBoost"
    )

    results.append(xgb_result)

    # -----------------------------------------------------
    # MODEL COMPARISON
    # -----------------------------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "macro_f1",
        ascending=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("FINAL MODEL COMPARISON")
    print("=" * 55)

    print(comparison.to_string(index=False))

    best_model = comparison.iloc[0]["model"]

    print("\nBest model based on Macro F1:", best_model)

    print("\nAll results saved in:")
    print(OUTPUT_DIR)

    print("\nCWRU FAULT DIAGNOSIS COMPLETED!")


if __name__ == "__main__":
    main()