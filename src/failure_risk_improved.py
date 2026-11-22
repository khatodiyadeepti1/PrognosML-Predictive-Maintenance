from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# =====================================================
# 1. PATHS AND CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT / "data" / "processed"
    / "feature_engineered" / "C-MAPSS"
)

RUL_DIR = ROOT / "data" / "processed" / "C-MAPSS"

OUTPUT_DIR = ROOT / "models" / "failure_risk_improved"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

CLASSES = ["High", "Low", "Medium"]

RANDOM_STATE = 42


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def assign_risk(rul):

    if rul <= 15:
        return "High"

    elif rul <= 30:
        return "Medium"

    return "Low"


def calculate_metrics(y_true, y_pred):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Macro_F1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "Weighted_F1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "High_Precision": precision_score(
            y_true,
            y_pred,
            labels=["High"],
            average="micro",
            zero_division=0
        ),

        "High_Recall": recall_score(
            y_true,
            y_pred,
            labels=["High"],
            average="micro",
            zero_division=0
        ),

        "Medium_Recall": recall_score(
            y_true,
            y_pred,
            labels=["Medium"],
            average="micro",
            zero_division=0
        )
    }


def load_official_rul(path, expected_count):

    """
    Reads official RUL labels robustly.

    Handles:
    - CSV with or without a header
    - Extra index columns
    - Non-numeric header rows

    Selects the column containing exactly the
    expected number of numeric RUL values.
    """

    raw = pd.read_csv(path, header=None)

    candidates = []

    for column in raw.columns:

        numeric = pd.to_numeric(
            raw[column],
            errors="coerce"
        ).dropna()

        if len(numeric) == expected_count:

            candidates.append(
                numeric.to_numpy(dtype=float)
            )

    if not candidates:

        raise ValueError(
            f"Could not find exactly {expected_count} "
            f"numeric RUL labels in {path.name}. "
            f"CSV shape: {raw.shape}. "
            "Inspect the RUL file before proceeding."
        )

    # Prefer the first matching column.
    return candidates[0]


def tune_thresholds(y_true, probabilities, classes):

    """
    Tune class probability multipliers on validation data only.

    The selected multipliers maximise macro F1 while
    requiring at least 50% High-risk recall when possible.
    """

    best_score = -1
    best_weights = None
    best_predictions = None

    high_index = list(classes).index("High")
    medium_index = list(classes).index("Medium")

    for high_weight in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:

        for medium_weight in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:

            weights = np.ones(len(classes))

            weights[high_index] = high_weight
            weights[medium_index] = medium_weight

            adjusted = probabilities * weights

            adjusted = adjusted / adjusted.sum(
                axis=1,
                keepdims=True
            )

            predictions = np.array(classes)[
                np.argmax(adjusted, axis=1)
            ]

            macro_f1 = f1_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )

            high_recall = recall_score(
                y_true,
                predictions,
                labels=["High"],
                average="micro",
                zero_division=0
            )

            if high_recall < 0.50:
                continue

            if macro_f1 > best_score:

                best_score = macro_f1
                best_weights = weights.copy()
                best_predictions = predictions.copy()

    # Fallback if the validation constraint cannot be met.
    if best_weights is None:

        best_weights = np.ones(len(classes))

        best_predictions = np.array(classes)[
            np.argmax(probabilities, axis=1)
        ]

    return best_weights, best_predictions


def reorder_probabilities(probabilities, source_classes):

    """
    Reorders probabilities into the consistent
    High, Low, Medium class order.
    """

    source_classes = list(source_classes)

    indices = [
        source_classes.index(class_name)
        for class_name in CLASSES
    ]

    return probabilities[:, indices]


# =====================================================
# 3. RESULT STORAGE
# =====================================================

validation_results = []
official_results = []
all_official_predictions = []


# =====================================================
# 4. PROCESS FOUR C-MAPSS DATASETS
# =====================================================

for fd in SUBSETS:

    print("\n" + "=" * 65)
    print(f"IMPROVED FAILURE RISK: {fd}")
    print("=" * 65)

    subset_dir = OUTPUT_DIR / fd
    subset_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # LOAD TRAINING DATA
    # -------------------------------------------------

    train_path = DATA_DIR / f"train_{fd}_engineered.csv"

    df = pd.read_csv(train_path)

    df = df.dropna(
        subset=["unit_id", "cycle", "RUL"]
    ).copy()

    df["risk_category"] = df["RUL"].apply(assign_risk)

    excluded = {
        "unit_id",
        "cycle",
        "RUL",
        "risk_level",
        "risk_category",
        "risk_encoded",
        "risk"
    }

    features = [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in excluded
    ]

    X = df[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Training-only imputation values
    medians = X.median()

    X = X.fillna(medians)

    y = df["risk_category"].astype(str)

    groups = df["unit_id"]

    print("Dataset shape:", df.shape)
    print("Number of features:", len(features))

    # -------------------------------------------------
    # ENGINE-WISE TRAIN / VALIDATION SPLIT
    # -------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    train_engines = set(groups.iloc[train_idx])
    val_engines = set(groups.iloc[val_idx])

    X_train = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].copy()

    validation_df = df.iloc[val_idx].copy()

    print("\nTraining engines:", len(train_engines))
    print("Validation engines:", len(val_engines))

    print("\nTraining distribution:")
    print(y_train.value_counts())

    # -------------------------------------------------
    # ONE VALIDATION OBSERVATION PER ENGINE
    # -------------------------------------------------

    validation_rows = []

    rng = np.random.default_rng(RANDOM_STATE)

    for engine_id, engine_data in validation_df.groupby("unit_id"):

        engine_data = engine_data.sort_values("cycle")

        selected_position = rng.integers(
            0,
            len(engine_data)
        )

        validation_rows.append(
            engine_data.iloc[selected_position]
        )

    val_df = pd.DataFrame(validation_rows)

    X_val = val_df[features].replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(medians)

    y_val = val_df["risk_category"].astype(str).to_numpy()

    print("\nValidation distribution:")
    print(pd.Series(y_val).value_counts())

    # -------------------------------------------------
    # MODEL DEFINITIONS
    # -------------------------------------------------

    models = {

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist"
        )
    }

    model_results = []

    best_model = None
    best_model_name = None
    best_encoder = None
    best_weights = None
    best_validation_predictions = None

    best_macro_f1 = -1

    # -------------------------------------------------
    # TRAIN AND COMPARE MODELS
    # -------------------------------------------------

    for model_name, model in models.items():

        print("\nTraining", model_name, "...")

        label_encoder = None

        if model_name == "XGBoost":

            label_encoder = LabelEncoder()

            y_train_encoded = label_encoder.fit_transform(
                y_train
            )

            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train_encoded
            )

            model.fit(
                X_train,
                y_train_encoded,
                sample_weight=sample_weights
            )

            probability_classes = list(
                label_encoder.classes_
            )

        else:

            model.fit(X_train, y_train)

            probability_classes = list(model.classes_)

        # Validation probabilities
        raw_probabilities = model.predict_proba(X_val)

        probabilities = reorder_probabilities(
            raw_probabilities,
            probability_classes
        )

        weights, tuned_predictions = tune_thresholds(
            y_val,
            probabilities,
            CLASSES
        )

        metrics = calculate_metrics(
            y_val,
            tuned_predictions
        )

        metrics["Dataset"] = fd
        metrics["Model"] = model_name

        model_results.append(metrics)
        validation_results.append(metrics)

        print("\nValidation metrics:")

        for key, value in metrics.items():
            print(f"{key}: {value}")

        print("Probability weights:", weights)

        # Model selection based on validation Macro F1
        if metrics["Macro_F1"] > best_macro_f1:

            best_macro_f1 = metrics["Macro_F1"]

            best_model = model
            best_model_name = model_name
            best_encoder = label_encoder

            best_weights = weights.copy()

            best_validation_predictions = (
                tuned_predictions.copy()
            )

    # -------------------------------------------------
    # SAVE SELECTED MODEL
    # -------------------------------------------------

    print("\nSelected model:", best_model_name)

    selected_classes = (
        list(best_encoder.classes_)
        if best_encoder is not None
        else list(best_model.classes_)
    )

    model_package = {

        "model": best_model,

        "features": features,

        "classes": CLASSES,

        "probability_classes": selected_classes,

        "label_encoder": best_encoder,

        "class_weights": best_weights,

        "model_name": best_model_name,

        "subset": fd,

        "training_medians": medians.to_dict(),

        "risk_thresholds": {
            "High": 15,
            "Medium": 30
        }
    }

    joblib.dump(
        model_package,
        subset_dir / f"{fd}_best_failure_risk.pkl"
    )

    # -------------------------------------------------
    # VALIDATION REPORT
    # -------------------------------------------------

    print("\nSelected model validation report:")

    print(
        classification_report(
            y_val,
            best_validation_predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    # -------------------------------------------------
    # OFFICIAL TEST DATA
    # -------------------------------------------------

    print("\nEvaluating official test data...")

    test_path = DATA_DIR / f"test_{fd}_engineered.csv"

    rul_path = RUL_DIR / f"RUL_{fd}.csv"

    test_df = pd.read_csv(test_path)

    test_df = test_df.sort_values(
        ["unit_id", "cycle"]
    )

    final_df = (
        test_df.groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # Load and align official RUL labels
    official_rul = load_official_rul(
        rul_path,
        expected_count=len(final_df)
    )

    print("Test rows:", len(test_df))
    print("Test engines:", len(final_df))
    print("Official RUL labels:", len(official_rul))

    y_test = np.array([
        assign_risk(value)
        for value in official_rul
    ])

    X_test = final_df[features].replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(medians)

    # Predict probabilities
    raw_test_probabilities = best_model.predict_proba(
        X_test
    )

    probabilities = reorder_probabilities(
        raw_test_probabilities,
        selected_classes
    )

    adjusted_probabilities = (
        probabilities * best_weights
    )

    adjusted_probabilities = (
        adjusted_probabilities
        / adjusted_probabilities.sum(
            axis=1,
            keepdims=True
        )
    )

    y_pred = np.array(CLASSES)[
        np.argmax(adjusted_probabilities, axis=1)
    ]

    # -------------------------------------------------
    # OFFICIAL TEST METRICS
    # -------------------------------------------------

    official_metrics = calculate_metrics(
        y_test,
        y_pred
    )

    official_metrics["Dataset"] = fd
    official_metrics["Selected_Model"] = best_model_name

    official_results.append(official_metrics)

    print("\nOFFICIAL TEST RESULTS")

    for key, value in official_metrics.items():
        print(f"{key}: {value}")

    print("\nOfficial classification report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASSES,
            zero_division=0
        )
    )

    # -------------------------------------------------
    # CONFUSION MATRIX
    # -------------------------------------------------

    cm = confusion_matrix(
        y_test,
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

    plt.title(
        f"{fd} - Improved Failure Risk"
    )

    plt.tight_layout()

    plt.savefig(
        subset_dir / "official_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # -------------------------------------------------
    # SAVE OFFICIAL PREDICTIONS
    # -------------------------------------------------

    predictions_df = pd.DataFrame({

        "dataset": fd,

        "unit_id": final_df["unit_id"],

        "actual_RUL": official_rul,

        "actual_risk": y_test,

        "predicted_risk": y_pred,

        "high_probability": adjusted_probabilities[:, 0],

        "low_probability": adjusted_probabilities[:, 1],

        "medium_probability": adjusted_probabilities[:, 2]
    })

    predictions_df.to_csv(
        subset_dir / "official_predictions.csv",
        index=False
    )

    all_official_predictions.append(
        predictions_df
    )

    pd.DataFrame(model_results).to_csv(
        subset_dir / "validation_model_comparison.csv",
        index=False
    )


# =====================================================
# 5. SAVE CONSOLIDATED RESULTS
# =====================================================

validation_df = pd.DataFrame(validation_results)

official_df = pd.DataFrame(official_results)

validation_df.to_csv(
    OUTPUT_DIR / "validation_results.csv",
    index=False
)

official_df.to_csv(
    OUTPUT_DIR / "official_test_results.csv",
    index=False
)

combined_predictions = pd.concat(
    all_official_predictions,
    ignore_index=True
)

combined_predictions.to_csv(
    OUTPUT_DIR / "all_official_predictions.csv",
    index=False
)


# =====================================================
# 6. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("IMPROVED FAILURE RISK PIPELINE COMPLETED")
print("=" * 65)

print("\nVALIDATION RESULTS:")

print(
    validation_df.to_string(index=False)
)

print("\nOFFICIAL TEST RESULTS:")

print(
    official_df.to_string(index=False)
)

print("\nAll outputs saved at:")

print(OUTPUT_DIR)