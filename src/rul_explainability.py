from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "feature_engineered" / "C-MAPSS"
OUTPUT_DIR = ROOT / "models" / "explainability" / "RUL"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "unit_id", "cycle", "RUL",
    "risk_level", "risk_category", "risk_encoded"
}

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\n{'='*45}")
    print(f"RUL EXPLAINABILITY: {fd}")
    print("="*45)

    model_path = ROOT / "models" / f"rul_random_forest_{fd}.pkl"
    data_path = DATA_DIR / f"train_{fd}_engineered.csv"

    saved = joblib.load(model_path)

    if isinstance(saved, dict):
        model = saved.get("model")
        features = saved.get("feature_columns", saved.get("features"))
    else:
        model = saved
        features = None

    if model is None:
        raise ValueError(f"Model not found inside {model_path}")

    df = pd.read_csv(data_path)

    if features is None:
        features = [
            col for col in df.select_dtypes(include=np.number).columns
            if col not in EXCLUDED
        ]

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())

    sample = X.sample(
        n=min(100, len(X)),
        random_state=42
    )

    print("Dataset:", X.shape)
    print("Features:", len(features))

    # SHAP
    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    # Global feature importance
    importance = np.mean(np.abs(shap_values), axis=0)

    importance_df = pd.DataFrame({
        "Feature": features,
        "Mean_Absolute_SHAP": importance
    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / f"{fd}_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    top = importance_df.head(15).iloc[::-1]

    plt.barh(
        top["Feature"],
        top["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title(f"{fd} - RUL Global Feature Importance")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{fd}_global_importance.png",
        dpi=300
    )

    plt.close()

    # SHAP summary
    shap.summary_plot(
        shap_values,
        sample,
        max_display=15,
        show=False
    )

    plt.title(f"{fd} - RUL SHAP Summary")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{fd}_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Local explanation
    base_value = np.asarray(explainer.expected_value).flatten()[0]

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=float(base_value),
        data=sample.iloc[0].values,
        feature_names=features
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(f"{fd} - Individual RUL Explanation")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{fd}_local_explanation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Top 5 influential features:")
    print(importance_df.head(5).to_string(index=False))

    print(f"{fd} completed successfully!")

print("\nALL FOUR RUL XAI ANALYSES COMPLETED!")
print("Results saved at:", OUTPUT_DIR)