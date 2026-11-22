from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered"
    / "CWRU"
    / "CWRU_engineered.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "fault_diagnosis"
    / "cwru_random_forest.pkl"
)

OUTPUT_DIR = PROJECT_ROOT / "models" / "explainability" / "CWRU"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

print("Loading model and dataset...")

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
feature_columns = saved_model["feature_columns"]
class_names = saved_model["class_names"]

df = pd.read_csv(DATA_PATH)

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

y = df["fault_encoded"]
groups = df["filename"]

print("Dataset shape:", X.shape)
print("Features:", len(feature_columns))


# --------------------------------------------------
# RECREATE THE ORIGINAL GROUPED TEST SPLIT
# --------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

_, test_indices = next(
    splitter.split(X, y, groups)
)

X_test = X.iloc[test_indices].copy()

print("Test dataset shape:", X_test.shape)


# --------------------------------------------------
# SELECT A SAMPLE FOR SHAP
# --------------------------------------------------

sample_size = min(500, len(X_test))

X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print("SHAP sample size:", X_sample.shape)


# --------------------------------------------------
# SHAP EXPLANATION
# --------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_array = np.stack(shap_values, axis=-1)

else:
    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        if shap_array.shape[1] == len(feature_columns):
            pass
        elif shap_array.shape[0] == len(class_names):
            shap_array = np.transpose(shap_array, (1, 2, 0))
        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {shap_array.shape}"
            )

    elif shap_array.ndim == 2:
        shap_array = shap_array[:, :, np.newaxis]

print("SHAP values shape:", shap_array.shape)


# --------------------------------------------------
# GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

print("\nGenerating global feature importance...")

global_importance = np.mean(
    np.abs(shap_array),
    axis=(0, 2)
)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_SHAP": global_importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "global_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

plt.barh(
    importance_df["Feature"].head(15)[::-1],
    importance_df["Mean_Absolute_SHAP"].head(15)[::-1]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.title("Global Feature Importance - CWRU Fault Diagnosis")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "global_feature_importance.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# SHAP SUMMARY PLOT FOR EACH FAULT CLASS
# --------------------------------------------------

print("\nGenerating class-wise SHAP summary plots...")

for class_index, class_name in enumerate(class_names):

    plt.figure(figsize=(10, 7))

    shap.summary_plot(
        shap_array[:, :, class_index],
        X_sample,
        feature_names=feature_columns,
        max_display=15,
        show=False
    )

    plt.title(f"SHAP Summary - {class_name}")

    plt.tight_layout()

    safe_name = str(class_name).replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"shap_summary_{safe_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# LOCAL EXPLANATION FOR ONE PREDICTION
# --------------------------------------------------

print("\nGenerating local prediction explanation...")

sample = X_sample.iloc[[0]]

prediction = model.predict(sample)[0]
predicted_class = int(prediction)

base_values = np.asarray(explainer.expected_value)

if base_values.ndim == 0:
    base_value = float(base_values)
else:
    base_value = float(base_values.flatten()[predicted_class])

local_values = shap_array[0, :, predicted_class]

explanation = shap.Explanation(
    values=local_values,
    base_values=base_value,
    data=sample.iloc[0].values,
    feature_names=feature_columns
)

plt.figure(figsize=(10, 7))

shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.title(
    f"Local SHAP Explanation - {class_names[predicted_class]}"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "local_prediction_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nXAI ANALYSIS COMPLETED!")

print("Predicted fault:", class_names[predicted_class])

print("\nTop 10 Important Features:")

print(importance_df.head(10).to_string(index=False))

print("\nAll outputs saved in:")
print(OUTPUT_DIR)