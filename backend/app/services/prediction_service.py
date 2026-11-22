from pathlib import Path
import joblib
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered"
    / "C-MAPSS"
)

# Cache loaded models and datasets
rul_models = {}
rul_datasets = {}


def load_rul_model(dataset):

    if dataset not in ["FD001", "FD002", "FD003", "FD004"]:
        raise ValueError("Invalid C-MAPSS dataset")

    if dataset not in rul_models:

        model_path = MODELS_DIR / f"rul_random_forest_{dataset}.pkl"

        saved_model = joblib.load(model_path)

        rul_models[dataset] = saved_model

    return rul_models[dataset]


def load_test_dataset(dataset):

    if dataset not in rul_datasets:

        file_path = DATA_DIR / f"test_{dataset}_engineered.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        rul_datasets[dataset] = pd.read_csv(file_path)

    return rul_datasets[dataset]


def get_available_engines(dataset):

    df = load_test_dataset(dataset)

    return sorted(df["unit_id"].unique().tolist())


def predict_rul(dataset, engine_id):

    saved_model = load_rul_model(dataset)

    df = load_test_dataset(dataset)

    # Select the requested engine
    engine_data = df[df["unit_id"] == engine_id].copy()

    if engine_data.empty:
        raise ValueError("Engine not found")

    # Get the latest engine observation
    latest_data = engine_data.sort_values("cycle").iloc[[-1]]

    model = saved_model["model"]
    features = saved_model["features"]

    # Validate required features
    missing_features = [
        feature for feature in features
        if feature not in latest_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Prepare model input in exact training order
    X = latest_data[features]

    # Generate prediction
    prediction = float(model.predict(X)[0])

    return {
        "dataset": dataset,
        "engine_id": int(engine_id),
        "cycle": int(latest_data["cycle"].iloc[0]),
        "predicted_rul": round(max(0, prediction), 2)
    }

# ==========================================
# FAILURE RISK ASSESSMENT
# ==========================================

failure_risk_models = {}


def load_failure_risk_model(dataset):

    if dataset not in ["FD001", "FD002", "FD003", "FD004"]:
        raise ValueError("Invalid C-MAPSS dataset")

    if dataset not in failure_risk_models:

        model_path = (
            MODELS_DIR
            / "failure_risk_improved"
            / dataset
            / f"{dataset}_best_failure_risk.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Failure Risk model not found: {model_path}"
            )

        failure_risk_models[dataset] = joblib.load(model_path)

    return failure_risk_models[dataset]


def predict_failure_risk(dataset, engine_id):

    saved = load_failure_risk_model(dataset)

    df = load_test_dataset(dataset)

    engine_data = df[df["unit_id"] == engine_id].copy()

    if engine_data.empty:
        raise ValueError("Engine not found")

    latest_data = engine_data.sort_values("cycle").iloc[[-1]]

    model = saved["model"]
    features = saved["features"]

    # Prepare features in training order
    X = latest_data[features].copy()

    # Handle missing values using training medians
    medians = saved.get("training_medians", {})
    X = X.fillna(pd.Series(medians))

    # Generate class probabilities
    probabilities = model.predict_proba(X)[0]

    probability_classes = saved["probability_classes"]

    # Apply the saved class weights
    import numpy as np

    class_weights = np.asarray(
        saved["class_weights"],
        dtype=float
    )
    
    if len(class_weights) != len(probability_classes):
        raise ValueError("Class weights and probability classes do not match.")
    
    adjusted = probabilities * class_weights
    
    total = adjusted.sum()
    
    if total > 0:
        adjusted = adjusted / total
    else:
        adjusted = probabilities

    adjusted = adjusted / adjusted.sum()

    predicted_index = adjusted.argmax()
    predicted_risk = probability_classes[predicted_index]

    return {
        "dataset": dataset,
        "engine_id": int(engine_id),
        "cycle": int(latest_data["cycle"].iloc[0]),
        "predicted_risk": str(predicted_risk),
        "probabilities": {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(probability_classes, adjusted)
        }
    }

# ==========================================================
# ADVANCED PREDICTION SERVICES
# Degradation Forecasting, Anomaly Detection, Fault Diagnosis
# ==========================================================

from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "feature_engineered"


# ==========================================================
# 1. DEGRADATION FORECASTING
# ==========================================================

def predict_degradation(dataset):

    allowed = ["1st_test", "2nd_test", "3rd_test"]

    if dataset not in allowed:
        raise ValueError("Invalid IMS dataset")

    config_path = MODELS_DIR / f"degradation_model_{dataset}.pkl"

    data_path = (
        PROCESSED_DIR
        / "IMS_Bearing"
        / f"{dataset}_features_engineered.csv"
    )

    config = joblib.load(config_path)
    df = pd.read_csv(data_path)

    channel = config["selected_channel"]

    df = df[df["channel"] == channel].copy()

    if df.empty:
        raise ValueError("No data available for selected channel")

    # Aggregate window-level RMS into recording-level RMS
    history = (
        df.groupby("recording", as_index=False)["rms"]
        .median()
        .sort_values("recording")
    )

    rms_values = history["rms"].astype(float).to_numpy()

    method = config["method"]
    horizon = int(config["forecast_horizon"])
    window = int(config["moving_average_window"])

    if method == "moving_average":
        forecast_value = float(np.mean(rms_values[-window:]))

    elif method == "persistence":
        forecast_value = float(config["current_rms"])

    else:
        raise ValueError(f"Unsupported degradation method: {method}")

    forecast = [forecast_value] * horizon

    warning = float(config["warning_threshold"])
    critical = float(config["critical_threshold"])

    if forecast_value >= critical:
        condition = "Critical"
    elif forecast_value >= warning:
        condition = "Warning"
    else:
        condition = "Normal"

    return {
        "dataset": dataset,
        "method": method,
        "selected_channel": int(channel),
        "current_rms": float(config["current_rms"]),
        "baseline_rms": float(config["baseline_rms"]),
        "warning_threshold": warning,
        "critical_threshold": critical,
        "forecast_horizon": horizon,
        "forecast_rms": forecast,
        "forecast_condition": condition,
        "historical_recordings": len(history)
    }


# ==========================================================
# 2. TREND-AWARE ANOMALY DETECTION
# ==========================================================

def predict_anomalies(dataset):

    allowed = ["1st_test", "2nd_test", "3rd_test"]

    if dataset not in allowed:
        raise ValueError("Invalid IMS dataset")

    model_path = (
        MODELS_DIR
        / "anomaly_detection"
        / f"anomaly_model_{dataset}.pkl"
    )

    data_path = (
        PROCESSED_DIR
        / "IMS_Bearing"
        / f"{dataset}_features_engineered.csv"
    )

    saved = joblib.load(model_path)
    df = pd.read_csv(data_path)

    channel = saved["channel"]

    df = df[df["channel"] == channel].copy()

    if df.empty:
        raise ValueError("No anomaly detection data found")

    features = saved["feature_columns"]

    missing = [f for f in features if f not in df.columns]

    if missing:
        raise ValueError(f"Missing anomaly features: {missing}")

    # Use the latest recording
    latest_recording = df["recording"].max()

    latest = df[df["recording"] == latest_recording].copy()

    X = latest[features].replace(
        [np.inf, -np.inf], np.nan
    )

    X = X.fillna(0)

    model = saved["model"]

    predictions = model.predict(X)
    scores = model.decision_function(X)

    latest["anomaly_prediction"] = predictions
    latest["anomaly_score"] = scores

    anomalies = latest[latest["anomaly_prediction"] == -1]

    anomaly_windows = []

    for _, row in anomalies.iterrows():
        anomaly_windows.append({
            "window": int(row["window"]),
            "anomaly_score": round(float(row["anomaly_score"]), 6),
            "rms": round(float(row["rms"]), 6)
        })

    return {
        "dataset": dataset,
        "channel": int(channel),
        "latest_recording": str(latest_recording),
        "total_windows": len(latest),
        "anomaly_count": len(anomalies),
        "normal_count": len(latest) - len(anomalies),
        "anomaly_detected": len(anomalies) > 0,
        "anomalous_windows": anomaly_windows
    }


# ==========================================================
# 3. INTELLIGENT FAULT DIAGNOSIS
# ==========================================================

def predict_fault_diagnosis(filename):

    model_path = (
        MODELS_DIR
        / "fault_diagnosis"
        / "fault_diagnosis_model.pkl"
    )

    data_path = (
        PROCESSED_DIR
        / "CWRU"
        / "CWRU_engineered.csv"
    )

    saved = joblib.load(model_path)
    df = pd.read_csv(data_path)

    # Match the requested source filename
    selected = df[
        df["filename"].astype(str).str.endswith(filename)
    ].copy()

    if selected.empty:
        raise ValueError(f"CWRU file not found: {filename}")

    features = saved["feature_columns"]

    missing = [f for f in features if f not in selected.columns]

    if missing:
        raise ValueError(f"Missing fault diagnosis features: {missing}")

    X = selected[features].replace(
        [np.inf, -np.inf], np.nan
    )

    X = X.fillna(0)

    model = saved["model"]

    # Predict each available window
    predictions = model.predict(X)

    # Average probabilities across windows
    probabilities = model.predict_proba(X)

    average_probabilities = probabilities.mean(axis=0)

    classes = model.classes_

    id_to_label = saved["id_to_label"]

    results = {}

    for class_id, probability in zip(
        classes, average_probabilities
    ):
        results[str(id_to_label[int(class_id)])] = round(
            float(probability), 4
        )

    predicted_id = int(
        classes[np.argmax(average_probabilities)]
    )

    predicted_fault = str(id_to_label[predicted_id])

    return {
        "dataset": "CWRU",
        "filename": filename,
        "predicted_fault": predicted_fault,
        "fault_probabilities": results,
        "windows_analyzed": len(selected)
    }