from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "failure_risk_classifier.pkl"

DATA_DIR = ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS"

OUTPUT_DIR = ROOT / "models" / "explainability" / "Failure_Risk"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading Failure Risk model...")

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]
classes = saved["classes"]

print("Model:", type(model).__name__)
print("Features:", len(features))
print("Classes:", classes)


# --------------------------------------------------
# LOAD C-MAPSS DATASETS
# --------------------------------------------------

print("\nLoading C-MAPSS datasets...")

dataframes = []

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    file_path = DATA_DIR / f"train_{fd}_engineered.csv"

    df = pd.read_csv(file_path)

    dataframes.append(df)

    print(f"{fd}: {df.shape}")

data = pd.concat(dataframes, ignore_index=True)

X = data[features].apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

print("\nCombined dataset:", X.shape)


# --------------------------------------------------
# SELECT REPRESENTATIVE SAMPLE
# --------------------------------------------------

sample_size = min(500, len(X))

X_sample = X.sample(
    n=sample_size,
    random_state=42
)

print("SHAP sample:", X_sample.shape)


# --------------------------------------------------
# CALCULATE SHAP VALUES
# --------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

if isinstance(shap_values, list):

    shap_array = np.stack(shap_values, axis=-1)

else:

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:

        if shap_array.shape[1] == len(features):
            pass

        elif shap_array.shape[0] == len(classes):
            shap_array = np.transpose(
                shap_array, (1, 2, 0)
            )

        else:
            raise ValueError(
                f"Unexpected SHAP shape: {shap_array.shape}"
            )

    elif shap_array.ndim == 2:
        shap_array = shap_array[:, :, np.newaxis]

print("SHAP shape:", shap_array.shape)


# --------------------------------------------------
# GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

print("\nGenerating global feature importance...")

importance = np.mean(
    np.abs(shap_array),
    axis=(0, 2)
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "failure_risk_global_importance.csv",
    index=False
)

plt.figure(figsize=(11, 8))

top_features = importance_df.head(15).iloc[::-1]

plt.barh(
    top_features["Feature"],
    top_features["Mean_Absolute_SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("Failure Risk - Global Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "failure_risk_global_importance.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# CLASS-WISE SHAP SUMMARY
# --------------------------------------------------

print("\nGenerating class-wise explanations...")

for i, class_name in enumerate(classes):

    plt.figure(figsize=(11, 8))

    shap.summary_plot(
        shap_array[:, :, i],
        X_sample,
        max_display=15,
        show=False
    )

    plt.title(f"Failure Risk SHAP - {class_name}")

    plt.tight_layout()

    safe_name = str(class_name).replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"shap_summary_{safe_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# LOCAL EXPLANATION
# --------------------------------------------------

print("\nGenerating local prediction explanation...")

sample = X_sample.iloc[[0]]

prediction = model.predict(sample)[0]

# Model returns string labels
predicted_class = str(prediction)

# Find corresponding SHAP class index
class_index = list(classes).index(predicted_class)

base_values = np.asarray(explainer.expected_value)

base_value = float(base_values.flatten()[class_index])

local_values = shap_array[0, :, class_index]

explanation = shap.Explanation(
    values=local_values,
    base_values=base_value,
    data=sample.iloc[0].values,
    feature_names=features
)

shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.title(f"Failure Risk Prediction: {predicted_class}")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "failure_risk_local_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\nFAILURE RISK XAI COMPLETED!")

print("Predicted risk category:", predicted_class)

print("\nTop 10 Influential Features:")

print(importance_df.head(10).to_string(index=False))

print("\nOutputs saved at:")
print(OUTPUT_DIR)