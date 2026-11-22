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
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "feature_engineered" / "C-MAPSS"
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

comparison_results = []
class_results = []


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

    print("\n" + "=" * 65)
    print(f"MODEL COMPARISON: {subset}")
    print("=" * 65)

    # --------------------------------------
    # Load dataset
    # --------------------------------------

    files = list(
        DATA_DIR.rglob(f"*train*{subset}*.csv")
    )

    if not files:
        raise FileNotFoundError(
            f"Training dataset missing: {subset}"
        )

    df = pd.read_csv(files[0])

    print("Dataset:", files[0].name)
    print("Shape:", df.shape)

    # --------------------------------------
    # Prepare data
    # --------------------------------------

    required = ["unit_id", "RUL", "risk_category"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.dropna(subset=required).copy()

    # Verify risk labels
    expected_risk = np.select(
        [
            df["RUL"] <= 15,
            (df["RUL"] > 15) & (df["RUL"] <= 30),
            df["RUL"] > 30
        ],
        ["High", "Medium", "Low"],
        default="Unknown"
    )

    if not np.array_equal(
        df["risk_category"].astype(str).to_numpy(),
        expected_risk
    ):
        raise ValueError(
            f"Risk label mismatch in {subset}"
        )

    feature_columns = [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in excluded_columns
    ]

    X = df[feature_columns]
    y = df["risk_category"].astype(str)
    groups = df["unit_id"]

    # --------------------------------------
    # Encode labels for XGBoost
    # --------------------------------------

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # --------------------------------------
    # Same engine-wise split for both models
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

    y_train_encoded = y_encoded[train_idx]
    y_val_encoded = y_encoded[val_idx]

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    print(
        "Training engines:",
        groups.iloc[train_idx].nunique()
    )

    print(
        "Validation engines:",
        groups.iloc[val_idx].nunique()
    )

    if set(y_val.unique()) - set(y_train.unique()):
        raise ValueError(
            f"Missing validation classes in training: {subset}"
        )

    # ======================================
    # 4. RANDOM FOREST
    # ======================================

    print("\nTraining Random Forest...")

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    rf_predictions = rf_model.predict(X_val)

    # ======================================
    # 5. XGBOOST
    # ======================================

    print("\nTraining XGBoost...")

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train_encoded
    )

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    xgb_model.fit(
        X_train,
        y_train_encoded,
        sample_weight=sample_weights,
        verbose=False
    )

    xgb_predictions_encoded = xgb_model.predict(X_val)

    xgb_predictions = encoder.inverse_transform(
        xgb_predictions_encoded.astype(int)
    )

    # ======================================
    # 6. EVALUATION FUNCTION
    # ======================================

    def evaluate_model(name, actual, predicted):

        accuracy = accuracy_score(actual, predicted)

        balanced_acc = balanced_accuracy_score(
            actual, predicted
        )

        macro_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        )

        high_precision = precision_score(
            actual,
            predicted,
            labels=["High"],
            average="micro",
            zero_division=0
        )

        high_recall = recall_score(
            actual,
            predicted,
            labels=["High"],
            average="micro",
            zero_division=0
        )

        medium_f1 = f1_score(
            actual,
            predicted,
            labels=["Medium"],
            average="micro",
            zero_division=0
        )

        print(f"\n{name} RESULTS")
        print(f"Accuracy          : {accuracy:.4f}")
        print(f"Balanced Accuracy : {balanced_acc:.4f}")
        print(f"Macro F1          : {macro_f1:.4f}")
        print(f"Weighted F1       : {weighted_f1:.4f}")
        print(f"High Precision    : {high_precision:.4f}")
        print(f"High Recall       : {high_recall:.4f}")
        print(f"Medium F1         : {medium_f1:.4f}")

        print("\nClassification Report:")

        print(
            classification_report(
                actual,
                predicted,
                labels=["High", "Low", "Medium"],
                zero_division=0
            )
        )

        return {
            "Dataset": subset,
            "Model": name,
            "Accuracy": accuracy,
            "Balanced_Accuracy": balanced_acc,
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1,
            "High_Precision": high_precision,
            "High_Recall": high_recall,
            "Medium_F1": medium_f1
        }

    # ======================================
    # 7. COMPARE BOTH MODELS
    # ======================================

    rf_result = evaluate_model(
        "Random Forest",
        y_val,
        rf_predictions
    )

    xgb_result = evaluate_model(
        "XGBoost",
        y_val,
        xgb_predictions
    )

    comparison_results.extend([
        rf_result,
        xgb_result
    ])

    # ======================================
    # 8. CLASS-WISE COMPARISON
    # ======================================

    for model_name, predictions in [
        ("Random Forest", rf_predictions),
        ("XGBoost", xgb_predictions)
    ]:

        report = classification_report(
            y_val,
            predictions,
            labels=["High", "Low", "Medium"],
            output_dict=True,
            zero_division=0
        )

        for class_name in ["High", "Low", "Medium"]:

            metrics = report[class_name]

            class_results.append({
                "Dataset": subset,
                "Model": model_name,
                "Risk_Class": class_name,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1_Score": metrics["f1-score"]
            })

    # ======================================
    # 9. CONFUSION MATRICES
    # ======================================

    for model_name, predictions in [
        ("Random Forest", rf_predictions),
        ("XGBoost", xgb_predictions)
    ]:

        cm = confusion_matrix(
            y_val,
            predictions,
            labels=["High", "Low", "Medium"]
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["High", "Low", "Medium"],
            yticklabels=["High", "Low", "Medium"]
        )

        plt.xlabel("Predicted Risk")
        plt.ylabel("Actual Risk")

        plt.title(
            f"{model_name} - {subset} Confusion Matrix"
        )

        plt.tight_layout()

        safe_name = model_name.lower().replace(" ", "_")

        plt.savefig(
            MODEL_DIR / f"{safe_name}_{subset}_comparison.png",
            dpi=300
        )

        plt.close()


# ==========================================
# 10. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(comparison_results)

class_df = pd.DataFrame(class_results)

results_df.to_csv(
    MODEL_DIR / "failure_risk_rf_xgb_comparison.csv",
    index=False
)

class_df.to_csv(
    MODEL_DIR / "failure_risk_rf_xgb_class_results.csv",
    index=False
)


# ==========================================
# 11. FINAL RESULTS
# ==========================================

print("\n" + "=" * 75)
print("FINAL RANDOM FOREST VS XGBOOST COMPARISON")
print("=" * 75)

print(
    results_df.to_string(index=False)
)

print("\nCLASS-WISE COMPARISON")

print(
    class_df.to_string(index=False)
)

print("\nAll four datasets compared successfully!")

print("\nComparison files saved in models folder.")
