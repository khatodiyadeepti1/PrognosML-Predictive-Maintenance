from pathlib import Path
import warnings
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =====================================================
# 1. PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT / "data" / "processed"
    / "feature_engineered" / "C-MAPSS"
)

MODEL_DIR = ROOT / "models" / "failure_risk_improved"

OUTPUT_DIR = (
    ROOT / "models" / "explainability"
    / "Failure_Risk_Improved"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

CLASSES = ["High", "Low", "Medium"]

SAMPLE_SIZE = 500


# =====================================================
# 2. SHAP VALUE NORMALISATION
# =====================================================

def extract_class_shap(shap_values, expected_value, n_features):

    """
    Supports SHAP list and ndarray output formats.
    Returns one (samples, features) array per class.
    """

    if isinstance(shap_values, list):

        class_values = [
            np.asarray(value)
            for value in shap_values
        ]

    else:

        values = np.asarray(shap_values)

        if values.ndim == 2:
            class_values = [values]

        elif values.ndim == 3:

            if values.shape[1] == n_features:
                # (samples, features, classes)
                class_values = [
                    values[:, :, i]
                    for i in range(values.shape[2])
                ]

            elif values.shape[2] == n_features:
                # (samples, classes, features)
                class_values = [
                    values[:, i, :]
                    for i in range(values.shape[1])
                ]

            else:
                raise ValueError(
                    f"Unexpected SHAP shape: {values.shape}"
                )

        else:
            raise ValueError(
                f"Unsupported SHAP dimensions: {values.shape}"
            )

    if len(class_values) != len(CLASSES):
        raise ValueError(
            f"Expected {len(CLASSES)} class outputs, "
            f"received {len(class_values)}."
        )

    expected = np.asarray(expected_value)

    if expected.ndim == 0:
        base_values = [float(expected)] * len(class_values)

    else:
        expected = expected.flatten()
        base_values = [
            float(expected[i])
            for i in range(len(class_values))
        ]

    return class_values, base_values


# =====================================================
# 3. PROCESS EACH DATASET
# =====================================================

for fd in SUBSETS:

    print("\n" + "=" * 60)
    print(f"FAILURE RISK SHAP ANALYSIS: {fd}")
    print("=" * 60)

    subset_output = OUTPUT_DIR / fd
    subset_output.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # LOAD SAVED MODEL
    # -------------------------------------------------

    model_path = (
        MODEL_DIR / fd
        / f"{fd}_best_failure_risk.pkl"
    )

    print("Loading model...")

    package = joblib.load(model_path)

    model = package["model"]
    features = package["features"]

    probability_classes = package["probability_classes"]

    print("Model:", package["model_name"])
    print("Features:", len(features))
    print("Classes:", probability_classes)

    # -------------------------------------------------
    # LOAD OFFICIAL TEST DATA
    # -------------------------------------------------

    print("\nLoading test data...")

    test_path = DATA_DIR / f"test_{fd}_engineered.csv"

    test_df = pd.read_csv(test_path)

    final_df = (
        test_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    X = final_df[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    medians = pd.Series(
        package["training_medians"]
    )

    X = X.fillna(medians)

    # Deterministic sample
    X_sample = X.sample(
        n=min(SAMPLE_SIZE, len(X)),
        random_state=42
    ).copy()

    print("Dataset shape:", X.shape)
    print("SHAP sample:", X_sample.shape)

    # -------------------------------------------------
    # CALCULATE SHAP
    # -------------------------------------------------

    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False
    )

    class_values, base_values = extract_class_shap(
        shap_values,
        explainer.expected_value,
        len(features)
    )

    # -------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # -------------------------------------------------

    print("\nGenerating global feature importance...")

    importance = np.mean(
        np.stack([
            np.abs(values)
            for values in class_values
        ]),
        axis=(0, 1)
    )

    importance_df = pd.DataFrame({
        "Feature": features,
        "Mean_Absolute_SHAP": importance
    })

    importance_df = importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.to_csv(
        subset_output / "global_feature_importance.csv",
        index=False
    )

    # Global importance plot
    plt.figure(figsize=(11, 8))

    top_features = importance_df.head(20).sort_values(
        "Mean_Absolute_SHAP"
    )

    plt.barh(
        top_features["Feature"],
        top_features["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")

    plt.title(f"{fd} - Global Feature Importance")

    plt.tight_layout()

    plt.savefig(
        subset_output / "global_feature_importance.png",
        dpi=300
    )

    plt.close()

    # -------------------------------------------------
    # CLASS-WISE SHAP EXPLANATIONS
    # -------------------------------------------------

    print("\nGenerating class-wise SHAP plots...")

    for class_index, class_name in enumerate(CLASSES):

        values = class_values[class_index]

        plt.figure(figsize=(10, 8))

        shap.summary_plot(
            values,
            X_sample,
            feature_names=features,
            max_display=20,
            show=False
        )

        plt.title(
            f"{fd} - SHAP Explanation: {class_name} Risk"
        )

        plt.tight_layout()

        plt.savefig(
            subset_output / f"shap_summary_{class_name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # -------------------------------------------------
    # LOCAL HIGH-RISK EXPLANATION
    # -------------------------------------------------

    print("\nGenerating local High-risk explanation...")

    predicted = model.predict(X_sample)

    if package["label_encoder"] is not None:

        predicted = package["label_encoder"].inverse_transform(
            predicted.astype(int)
        )

    predicted = np.asarray(predicted).astype(str)

    high_indices = np.where(predicted == "High")[0]

    if len(high_indices) > 0:

        local_index = high_indices[0]

        high_class_index = CLASSES.index("High")

        local_explanation = shap.Explanation(
            values=class_values[high_class_index][local_index],
            base_values=base_values[high_class_index],
            data=X_sample.iloc[local_index].to_numpy(),
            feature_names=features
        )

        plt.figure(figsize=(11, 8))

        shap.plots.waterfall(
            local_explanation,
            max_display=15,
            show=False
        )

        plt.title(
            f"{fd} - Local High-Risk Explanation"
        )

        plt.tight_layout()

        plt.savefig(
            subset_output / "high_risk_local_explanation.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    else:

        print(
            "No High-risk predictions in this sample. "
            "Local High-risk plot skipped."
        )

    # -------------------------------------------------
    # TOP FEATURES
    # -------------------------------------------------

    print("\nTop 10 influential features:")

    print(
        importance_df.head(10).to_string(index=False)
    )

    print(f"\n{fd} SHAP analysis completed!")


# =====================================================
# 4. COMPLETION
# =====================================================

print("\n" + "=" * 60)
print("ALL FAILURE RISK SHAP ANALYSES COMPLETED!")
print("=" * 60)

print("Results saved at:")
print(OUTPUT_DIR)