from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
# 1. UNIFIED DEGRADATION FORECASTING
# Supports NASA C-MAPSS, IMS and CWRU
# ==========================================================

from sklearn.linear_model import LinearRegression


CMAPSS_DIR = PROCESSED_DIR / "C-MAPSS"
IMS_DIR = PROCESSED_DIR / "IMS_Bearing"
CWRU_DIR = PROCESSED_DIR / "CWRU"

DEGRADATION_OUTPUT_DIR = MODELS_DIR / "unified_degradation"


# ----------------------------------------------------------
# COMMON FORECASTING FUNCTIONS
# ----------------------------------------------------------

def generate_trend_forecast(values, horizon=20):

    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    )

    values = values.replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy(dtype=float)

    if len(values) < 8:
        return [], "insufficient_data"

    recent = values[-min(30, len(values)):]

    X = np.arange(len(recent)).reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, recent)

    future_X = np.arange(
        len(recent),
        len(recent) + horizon
    ).reshape(-1, 1)

    predictions = model.predict(future_X)

    predictions = np.maximum(predictions, 0)

    return predictions.tolist(), "linear_trend"


def calculate_condition(current, baseline):

    if baseline is None or baseline <= 0:
        return "Unknown", None, None

    warning = baseline * 1.5
    critical = baseline * 2.0

    if current >= critical:
        condition = "Critical"

    elif current >= warning:
        condition = "Warning"

    else:
        condition = "Normal"

    return condition, warning, critical


def build_degradation_response(
    dataset,
    source,
    item,
    values,
    indicator_name,
    baseline,
    horizon=20,
    extra=None
):

    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    ).replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy(dtype=float)

    if len(values) == 0:
        raise ValueError(
            f"No valid measurements available for {dataset}"
        )

    current = float(values[-1])

    forecast, method = generate_trend_forecast(
        values,
        horizon
    )

    condition, warning, critical = calculate_condition(
        current,
        baseline
    )

    response = {

        "dataset": dataset,

        "source": source,

        "item": str(item),

        "method": method,

        "indicator_name": indicator_name,

        "current_rms": current,

        "baseline_rms": float(baseline),

        "current_value": current,

        "baseline": float(baseline),

        "warning_threshold": warning,

        "critical_threshold": critical,

        "forecast_horizon": len(forecast),

        "forecast_rms": forecast,

        "forecast_values": forecast,

        "forecast_condition": condition,

        "current_condition": condition,

        "historical_values": values.tolist(),

        "historical_points": len(values),

        "forecast_status": (
            "Forecast generated"
            if forecast
            else "Insufficient sequential data for forecasting"
        ),

        "interpretation": (
            "Warning and critical thresholds use 1.5x and 2x "
            "the initial baseline as heuristic screening levels. "
            "They are not validated engineering failure limits."
        )
    }

    if extra:
        response.update(extra)

    return response


# ----------------------------------------------------------
# NASA C-MAPSS ENGINE FORECASTING
# ----------------------------------------------------------

def forecast_cmapss(dataset):

    if dataset not in [
        "FD001", "FD002", "FD003", "FD004"
    ]:
        raise ValueError("Invalid C-MAPSS dataset")

    file_path = (
        CMAPSS_DIR
        / f"test_{dataset}_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"C-MAPSS file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if not {"unit_id", "cycle"}.issubset(df.columns):
        raise ValueError(
            "C-MAPSS dataset must contain unit_id and cycle"
        )

    # Original sensor columns only.
    sensor_columns = [
        col for col in df.columns
        if col.startswith("sensor_")
        and col.replace("sensor_", "").isdigit()
    ]

    if not sensor_columns:
        raise ValueError(
            "Original sensor columns were not found."
        )

    engine_results = []

    df = df.sort_values(
        ["unit_id", "cycle"]
    )

    for engine_id, engine in df.groupby(
        "unit_id", sort=True
    ):

        engine = engine.sort_values(
            "cycle"
        ).reset_index(drop=True)

        usable_sensors = [
            col for col in sensor_columns
            if pd.to_numeric(
                engine[col], errors="coerce"
            ).notna().sum() >= 8
        ]

        if not usable_sensors:
            continue

        sensor_data = engine[
            usable_sensors
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Initial operating baseline.
        baseline_rows = max(
            3,
            int(len(engine) * 0.20)
        )

        initial = sensor_data.iloc[
            :baseline_rows
        ]

        means = initial.mean()

        scales = initial.std()

        full_scales = sensor_data.std()

        scales = scales.where(
            scales > 0,
            full_scales
        ).fillna(1.0).replace(0, 1.0)

        # Composite sensor-change indicator.
        indicator = (
            sensor_data
            .subtract(means)
            .divide(scales)
            .abs()
            .mean(axis=1)
            .replace(
                [np.inf, -np.inf], np.nan
            )
            .interpolate(
                limit_direction="both"
            )
            .fillna(0)
            .to_numpy()
        )

        baseline = float(
            np.median(
                indicator[:baseline_rows]
            )
        )

        result = build_degradation_response(
            dataset=dataset,
            source="NASA C-MAPSS",
            item=f"Engine {engine_id}",
            values=indicator,
            indicator_name="Normalized sensor change",
            baseline=max(baseline, 1e-9),
            extra={
                "engine_id": int(engine_id),

                "cycle_start": int(
                    engine["cycle"].min()
                ),

                "cycle_end": int(
                    engine["cycle"].max()
                ),

                "sensor_count": len(usable_sensors),

                "rul_used_for_forecast": False
            }
        )

        engine_results.append(result)

    if not engine_results:
        raise ValueError(
            f"No valid engine trajectories found in {dataset}"
        )

    return {

        "dataset": dataset,

        "source": "NASA C-MAPSS",

        "equipment_type": "Turbofan Engine",

        "total_engines": len(engine_results),

        "engines": engine_results,

        "message": (
            "Engine-wise sensor degradation analysis completed."
        )
    }


# ----------------------------------------------------------
# IMS BEARING FORECASTING
# ----------------------------------------------------------

def forecast_ims(dataset):

    allowed = [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]

    if dataset not in allowed:
        raise ValueError("Invalid IMS dataset")

    config_path = (
        MODELS_DIR
        / f"degradation_model_{dataset}.pkl"
    )

    data_path = (
        IMS_DIR
        / f"{dataset}_features_engineered.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"IMS dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    if not {
        "recording", "channel", "rms"
    }.issubset(df.columns):
        raise ValueError(
            "IMS dataset is missing recording, channel or rms."
        )

    # Retain the existing selected channel when its model config exists.
    if config_path.exists():

        config = joblib.load(config_path)

        channel = config["selected_channel"]

        horizon = int(
            config.get("forecast_horizon", 20)
        )

    else:

        channel = int(
            sorted(df["channel"].dropna().unique())[0]
        )

        horizon = 20

    df = df[
        df["channel"] == channel
    ].copy()

    if df.empty:
        raise ValueError(
            "No IMS data available for selected channel."
        )
    
    history = (
        df.groupby(
            "recording",
            as_index=False
        )["rms"]
        .median()
        .sort_values("recording")
    )

    values = history["rms"].astype(
        float
    ).to_numpy()

    baseline_count = max(
        3,
        int(len(values) * 0.20)
    )

    baseline = float(
        np.median(
            values[:baseline_count]
        )
    )

    result = build_degradation_response(
        dataset=dataset,
        source="IMS Bearing",
        item=f"Channel {channel}",
        values=values,
        indicator_name="Vibration RMS",
        baseline=baseline,
        horizon=horizon,
        extra={
            "selected_channel": int(channel),

            "historical_recordings": len(history)
        }
    )

    return result


# ----------------------------------------------------------
# CWRU BEARING CONDITION ANALYSIS
# ----------------------------------------------------------

def forecast_cwru(dataset="cwru"):

    data_path = (
        CWRU_DIR
        / "CWRU_engineered.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"CWRU dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    if "rms" not in df.columns:
        raise ValueError(
            "CWRU RMS feature not found."
        )

    if "filename" not in df.columns:
        raise ValueError(
            "CWRU filename column is required to separate recordings."
        )

    group_columns = ["filename"]

    if "channel" in df.columns:
        group_columns.append("channel")

    if "window" in df.columns:
        df = df.sort_values(
            group_columns + ["window"]
        )

    recording_results = []

    for keys, group in df.groupby(
        group_columns,
        sort=True
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        values = pd.to_numeric(
            group["rms"],
            errors="coerce"
        ).dropna().to_numpy()

        if len(values) < 3:
            continue

        baseline_count = max(
            3,
            int(len(values) * 0.20)
        )

        baseline = float(
            np.median(
                values[:baseline_count]
            )
        )

        filename = str(keys[0])

        channel = (
            keys[1]
            if len(keys) > 1
            else "Unknown"
        )

        fault_label = (
            str(group["label"].iloc[0])
            if "label" in group.columns
            else "Unknown"
        )

        result = build_degradation_response(
            dataset="CWRU",
            source="CWRU Bearing",
            item=filename,
            values=values,
            indicator_name="Window vibration RMS",
            baseline=baseline,
            extra={
                "filename": filename,

                "channel": str(channel),

                "fault_label": fault_label,

                "windows_analyzed": len(values),

                "forecast_caveat": (
                    "CWRU is primarily a labelled fault-diagnosis "
                    "dataset, not continuous run-to-failure data. "
                    "Any within-recording trend is exploratory and "
                    "must not be interpreted as time-to-failure."
                )
            }
        )

        recording_results.append(result)

    if not recording_results:
        raise ValueError(
            "No CWRU recordings with sufficient sequential windows found."
        )

    return {

        "dataset": "CWRU",

        "source": "CWRU Bearing",

        "equipment_type": "Bearing",

        "total_recordings": len(recording_results),

        "recordings": recording_results
    }


# ----------------------------------------------------------
# MAIN API FUNCTION
# ----------------------------------------------------------

def predict_degradation(dataset):

    dataset = dataset.lower().strip()

    # NASA C-MAPSS
    if dataset in [
        "fd001", "fd002", "fd003", "fd004"
    ]:
        return forecast_cmapss(
            dataset.upper()
        )

    # IMS Bearing
    if dataset in [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]:
        return forecast_ims(dataset)

    # CWRU Bearing
    if dataset in [
        "cwru",
        "cwru_bearing"
    ]:
        return forecast_cwru("cwru")

    raise ValueError(
        "Invalid dataset. Choose FD001-FD004, "
        "1st_test-3rd_test or cwru."
    )

# ==========================================================
# 2. UNIFIED TREND-AWARE ANOMALY DETECTION
# NASA C-MAPSS | IMS BEARING | CWRU
# ==========================================================


def build_anomaly_model():

    return Pipeline([

        ("imputer", SimpleImputer(strategy="median")),

        ("scaler", StandardScaler()),

        ("detector", IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        ))

    ])


def run_anomaly_detection(df, features, model=None):

    X = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf], np.nan
    )

    valid = X.notna().any(axis=1)

    X = X.loc[valid]

    if len(X) < 2:
        raise ValueError(
            "Insufficient valid observations for anomaly detection."
        )

    if model is None:

        model = build_anomaly_model()

        predictions = model.fit_predict(X)

        scores = model.decision_function(X)

    else:

        predictions = model.predict(X)

        scores = model.decision_function(X)

    result = df.loc[X.index].copy()

    result["anomaly_prediction"] = predictions

    result["anomaly_score"] = scores

    result["anomaly_status"] = np.where(
        predictions == -1,
        "Anomaly",
        "Normal"
    )

    return result


def build_anomaly_summary(
    dataset,
    source,
    analysis_level,
    records,
    features,
    method
):

    total_windows = sum(
        item["total_windows"] for item in records
    )

    anomaly_count = sum(
        item["anomaly_count"] for item in records
    )

    normal_count = total_windows - anomaly_count

    detection_rate = (
        anomaly_count / total_windows * 100
        if total_windows else 0
    )

    anomalous_windows = []

    for record in records:

        for window in record["anomalous_windows"]:

            anomalous_windows.append({
                **window,
                "item": record["item"],
                "entity": record["item"]
            })

    return {

        "dataset": dataset,

        "source": source,

        "analysis_level": analysis_level,

        "method": method,

        "features_used": features,

        "total_windows": total_windows,

        "anomaly_count": anomaly_count,

        "normal_count": normal_count,

        "detection_rate": round(detection_rate, 2),

        "anomaly_detected": anomaly_count > 0,

        "total_entities": len(records),

        "records": records,

        "anomalous_windows": anomalous_windows,

        "message": "Anomaly analysis completed."

    }


def format_anomaly_records(
    df,
    group_column,
    identifier,
    features
):

    records = []

    for key, group in df.groupby(
        group_column,
        sort=True
    ):

        anomalies = group[
            group["anomaly_prediction"] == -1
        ]

        windows = []

        for _, row in anomalies.iterrows():

            windows.append({

                "window": int(
                    row["window"]
                ) if "window" in row else None,

                "cycle": int(
                    row["cycle"]
                ) if "cycle" in row else None,

                "anomaly_score": round(
                    float(row["anomaly_score"]), 6
                ),

                "severity": (
                    "High"
                    if row["anomaly_score"] < -0.5
                    else "Moderate"
                ),

                "rms": round(
                    float(row["rms"]), 6
                ) if "rms" in row else None

            })

        records.append({

            "item": str(key),

            identifier: str(key),

            "total_windows": len(group),

            "anomaly_count": len(anomalies),

            "normal_count": len(group) - len(anomalies),

            "detection_rate": round(
                len(anomalies) / len(group) * 100, 2
            ) if len(group) else 0,

            "anomalous_windows": windows

        })

    return records


# ----------------------------------------------------------
# NASA C-MAPSS ANOMALY DETECTION
# ----------------------------------------------------------

def detect_cmapss_anomalies(dataset):

    if dataset not in [
        "FD001", "FD002", "FD003", "FD004"
    ]:

        raise ValueError("Invalid C-MAPSS dataset")

    file_path = (
        PROCESSED_DIR
        / "C-MAPSS"
        / f"test_{dataset}_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"C-MAPSS dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if not {"unit_id", "cycle"}.issubset(df.columns):

        raise ValueError(
            "C-MAPSS requires unit_id and cycle columns."
        )

    features = [

        col for col in df.columns

        if col.startswith("sensor_")
        and col.replace("sensor_", "").isdigit()

    ]

    if not features:

        raise ValueError(
            "No original sensor features found."
        )

    analysed = run_anomaly_detection(
        df,
        features
    )

    records = format_anomaly_records(
        analysed,
        "unit_id",
        "engine_id",
        features
    )

    for record in records:

        record["item"] = f"Engine {record['item']}"

    return build_anomaly_summary(

        dataset=dataset,

        source="NASA C-MAPSS",

        analysis_level="Engine-wise",

        records=records,

        features=features,

        method="Isolation Forest"

    )


# ----------------------------------------------------------
# IMS BEARING ANOMALY DETECTION
# ----------------------------------------------------------

def detect_ims_anomalies(dataset):

    allowed = [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]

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

    if not model_path.exists():

        raise FileNotFoundError(
            f"IMS anomaly model not found: {model_path}"
        )

    if not data_path.exists():

        raise FileNotFoundError(
            f"IMS dataset not found: {data_path}"
        )

    saved = joblib.load(model_path)

    df = pd.read_csv(data_path)

    channel = saved["channel"]

    df = df[
        df["channel"] == channel
    ].copy()

    if df.empty:

        raise ValueError(
            "No IMS observations found for selected channel."
        )

    features = saved["feature_columns"]

    missing = [
        f for f in features
        if f not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing IMS anomaly features: {missing}"
        )

    model = saved["model"]

    analysed = run_anomaly_detection(
        df,
        features,
        model
    )

    records = format_anomaly_records(
        analysed,
        "recording",
        "recording",
        features
    )

    for record in records:

        record["channel"] = int(channel)

    result = build_anomaly_summary(

        dataset=dataset,

        source="IMS Bearing",

        analysis_level="Recording-wise",

        records=records,

        features=features,

        method="Trained Isolation Forest"

    )

    result["channel"] = int(channel)

    return result


# ----------------------------------------------------------
# CWRU BEARING ANOMALY DETECTION
# ----------------------------------------------------------

def detect_cwru_anomalies():

    file_path = (
        PROCESSED_DIR
        / "CWRU"
        / "CWRU_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"CWRU dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "filename" not in df.columns:

        raise ValueError(
            "CWRU filename column is missing."
        )

    if "window" not in df.columns:

        raise ValueError(
            "CWRU window column is missing."
        )

    excluded = {

        "filename",
        "label",
        "target",
        "class",
        "window",
        "recording"

    }

    features = [

        col for col in df.select_dtypes(
            include=np.number
        ).columns

        if col.lower() not in excluded

    ]

    if not features:

        raise ValueError(
            "No numeric CWRU features found."
        )

    group_columns = ["filename"]

    if "channel" in df.columns:

        group_columns.append("channel")

    df = df.sort_values(
        group_columns + ["window"]
    )

    analysed = run_anomaly_detection(
        df,
        features
    )

    records = []

    for keys, group in analysed.groupby(
        group_columns,
        sort=True
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        filename = str(keys[0])

        channel = (
            str(keys[1])
            if len(keys) > 1
            else "Unknown"
        )

        anomalies = group[
            group["anomaly_prediction"] == -1
        ]

        windows = []

        for _, row in anomalies.iterrows():

            windows.append({

                "window": int(row["window"]),

                "anomaly_score": round(
                    float(row["anomaly_score"]), 6
                ),

                "severity": (
                    "High"
                    if row["anomaly_score"] < -0.5
                    else "Moderate"
                ),

                "rms": round(
                    float(row["rms"]), 6
                ) if "rms" in row else None

            })

        records.append({

            "item": filename,

            "filename": filename,

            "channel": channel,

            "fault_label": (
                str(group["label"].iloc[0])
                if "label" in group.columns
                else "Unknown"
            ),

            "total_windows": len(group),

            "anomaly_count": len(anomalies),

            "normal_count": len(group) - len(anomalies),

            "detection_rate": round(
                len(anomalies) / len(group) * 100, 2
            ) if len(group) else 0,

            "anomalous_windows": windows

        })

    return build_anomaly_summary(

        dataset="CWRU",

        source="CWRU Bearing",

        analysis_level="Recording-wise",

        records=records,

        features=features,

        method="Isolation Forest"

    )


# ----------------------------------------------------------
# MAIN ANOMALY DETECTION API FUNCTION
# ----------------------------------------------------------

def predict_anomalies(dataset):

    dataset = dataset.lower().strip()

    # NASA C-MAPSS

    if dataset in [
        "fd001", "fd002", "fd003", "fd004"
    ]:

        return detect_cmapss_anomalies(
            dataset.upper()
        )

    # IMS Bearing

    if dataset in [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]:

        return detect_ims_anomalies(dataset)

    # CWRU Bearing

    if dataset in [
        "cwru",
        "cwru_bearing"
    ]:

        return detect_cwru_anomalies()

    raise ValueError(
        "Invalid dataset. Choose FD001-FD004, "
        "1st_test-3rd_test or cwru."
    )

# ==========================================================
# 3. UNIFIED INTELLIGENT FAULT DIAGNOSIS
# NASA C-MAPSS | IMS | CWRU
# ==========================================================

FAULT_MODEL_PATH = (
    MODELS_DIR
    / "fault_diagnosis"
    / "fault_diagnosis_model.pkl"
)

CMAPSS_DIAG_DIR = (
    PROCESSED_DIR / "C-MAPSS"
)

IMS_DIAG_DIR = (
    PROCESSED_DIR / "IMS_Bearing"
)

CWRU_DIAG_DIR = (
    PROCESSED_DIR / "CWRU"
)


# ----------------------------------------------------------
# COMMON MAINTENANCE RECOMMENDATIONS
# ----------------------------------------------------------

def get_diagnostic_recommendation(condition):

    recommendations = {

        "Normal":
            "Continue routine maintenance and periodic sensor monitoring.",

        "Ball":
            "Inspect rolling elements for pitting, cracks and surface wear. Check lubrication.",

        "Inner_Race":
            "Inspect the bearing inner race for localized damage and abnormal vibration.",

        "Outer_Race":
            "Inspect the outer race, bearing housing and mounting alignment.",

        "Abnormal_Sensor":
            "Inspect the identified sensor and associated equipment subsystem.",

        "Degradation":
            "Inspect equipment degradation indicators and schedule preventive maintenance.",

        "Unknown":
            "Collect additional sensor measurements and perform a detailed inspection."

    }

    return recommendations.get(
        condition,
        recommendations["Unknown"]
    )


# ----------------------------------------------------------
# COMMON SENSOR ANALYSIS
# ----------------------------------------------------------



# ----------------------------------------------------------
# NASA C-MAPSS DIAGNOSIS
# ----------------------------------------------------------

def diagnose_cmapss(dataset, engine_id):

    if dataset not in [
        "FD001", "FD002", "FD003", "FD004"
    ]:

        raise ValueError("Invalid C-MAPSS dataset")

    file_path = (
        CMAPSS_DIAG_DIR
        / f"test_{dataset}_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"C-MAPSS dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    engine = df[
        df["unit_id"] == int(engine_id)
    ].copy()

    if engine.empty:

        raise ValueError(
            f"Engine {engine_id} not found."
        )

    engine = engine.sort_values("cycle")

    sensor_features = [

        col for col in engine.columns

        if col.startswith("sensor_")
        and col.replace("sensor_", "").isdigit()

    ]

    if not sensor_features:

        raise ValueError(
            "No original sensor columns found."
        )

    sensor_results = analyse_sensor_deviations(
        engine,
        sensor_features
    )

    abnormal_sensors = [

        item for item in sensor_results

        if item["status"] == "Abnormal"

    ]

    top_sensor = (
        abnormal_sensors[0]
        if abnormal_sensors
        else None
    )

    condition = (
        "Abnormal_Sensor"
        if abnormal_sensors
        else "Normal"
    )

    return {

        "dataset": dataset,

        "source": "NASA C-MAPSS",

        "equipment": f"Engine {engine_id}",

        "engine_id": int(engine_id),

        "cycle": int(engine["cycle"].iloc[-1]),

        "diagnosis_type": "Sensor-based diagnostic assessment",

        "predicted_condition": condition,

        "fault_classification_available": False,

        "affected_component": (
            "Sensor-based indication; physical component not established."
        ),

        "affected_sensor": (
            top_sensor["sensor"]
            if top_sensor
            else "No abnormal sensor identified"
        ),

        "sensor_analysis": sensor_results,

        "abnormal_sensor_count": len(abnormal_sensors),

        "maintenance_recommendation":
            get_diagnostic_recommendation(condition),

        "confidence": None,

        "message": (
            "C-MAPSS provides degradation and sensor evidence, "
            "not verified mechanical fault labels."
        )

    }


# ----------------------------------------------------------
# IMS BEARING DIAGNOSIS
# ----------------------------------------------------------

def diagnose_ims(dataset, channel=None):

    if dataset not in [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]:

        raise ValueError("Invalid IMS dataset")

    file_path = (
        IMS_DIAG_DIR
        / f"{dataset}_features_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"IMS dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if channel is not None:

        df = df[
            df["channel"] == int(channel)
        ].copy()

    if df.empty:

        raise ValueError(
            "No observations found for selected channel."
        )

    features = [

        col for col in [

            "rms",
            "kurtosis",
            "skewness",
            "crest_factor",
            "peak_to_peak",
            "std",
            "variance"

        ]

        if col in df.columns

    ]

    if not features:

        raise ValueError(
            "IMS sensor features unavailable."
        )

    if "recording" in df.columns:

        df = df.sort_values(
            ["recording", "window"]
            if "window" in df.columns
            else ["recording"]
        )

    sensor_results = analyse_sensor_deviations(
        df,
        features
    )

    abnormal = [

        item for item in sensor_results

        if item["status"] == "Abnormal"

    ]

    top = abnormal[0] if abnormal else None

    condition = (
        "Abnormal_Sensor"
        if abnormal
        else "Normal"
    )

    return {

        "dataset": dataset,

        "source": "IMS Bearing",

        "equipment": "IMS Bearing",

        "channel": (
            int(channel)
            if channel is not None
            else "All available channels"
        ),

        "diagnosis_type": "Vibration-based bearing assessment",

        "predicted_condition": condition,

        "fault_classification_available": False,

        "affected_component":
            "Bearing vibration channel; specific defect not established.",

        "affected_sensor": (
            top["sensor"]
            if top
            else "No abnormal feature identified"
        ),

        "sensor_analysis": sensor_results,

        "abnormal_sensor_count": len(abnormal),

        "maintenance_recommendation":
            get_diagnostic_recommendation(condition),

        "confidence": None,

        "message": (
            "IMS analysis identifies unusual bearing vibration "
            "indicators. It does not classify specific physical defects."
        )

    }


# ----------------------------------------------------------
# CWRU BEARING FAULT DIAGNOSIS
# ----------------------------------------------------------

def diagnose_cwru(filename):

    if not filename.lower().endswith(".mat"):

        raise ValueError(
            "Please provide a valid CWRU MAT filename."
        )

    if "/" in filename or "\\" in filename:

        raise ValueError(
            "Only a dataset filename is accepted."
        )

    if not FAULT_MODEL_PATH.exists():

        raise FileNotFoundError(
            "CWRU fault diagnosis model not found."
        )

    file_path = (
        CWRU_DIAG_DIR
        / "CWRU_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            "CWRU engineered dataset not found."
        )

    saved = joblib.load(
        FAULT_MODEL_PATH
    )

    df = pd.read_csv(file_path)

    selected = df[
        df["filename"].astype(str).str.endswith(filename)
    ].copy()

    if selected.empty:

        raise ValueError(
            f"CWRU recording not found: {filename}"
        )

    features = saved["feature_columns"]

    missing = [
        feature for feature in features
        if feature not in selected.columns
    ]

    if missing:

        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = selected[features].replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    model = saved["model"]

    probabilities = model.predict_proba(X)

    average_probabilities = probabilities.mean(
        axis=0
    )

    classes = model.classes_

    id_to_label = saved["id_to_label"]

    probability_results = {}

    for class_id, probability in zip(
        classes,
        average_probabilities
    ):

        label = str(
            id_to_label[int(class_id)]
        )

        probability_results[label] = round(
            float(probability) * 100,
            2
        )

    predicted_id = int(
        classes[np.argmax(average_probabilities)]
    )

    predicted_fault = str(
        id_to_label[predicted_id]
    )

    # Determine affected component
    component_mapping = {

        "Normal":
            "No specific bearing fault identified",

        "Ball":
            "Rolling elements / bearing balls",

        "Inner_Race":
            "Bearing inner race",

        "Outer_Race":
            "Bearing outer race"

    }

    component = component_mapping.get(
        predicted_fault,
        "Unknown component"
    )

    # Model feature importance
    importance_results = []

    if hasattr(model, "feature_importances_"):

        importances = model.feature_importances_

        importance_results = [

            {

                "feature": feature,

                "importance": round(
                    float(importance),
                    6
                )

            }

            for feature, importance in zip(
                features,
                importances
            )

        ]

        importance_results.sort(
            key=lambda x: x["importance"],
            reverse=True
        )

    recommendation = get_diagnostic_recommendation(
        predicted_fault
    )

    return {

        "dataset": "CWRU",

        "source": "CWRU Bearing",

        "filename": filename,

        "diagnosis_type": "Supervised bearing fault classification",

        "predicted_condition": predicted_fault,

        "predicted_fault": predicted_fault,

        "affected_component": component,

        "fault_classification_available": True,

        "confidence": round(
            float(np.max(average_probabilities)) * 100,
            2
        ),

        "fault_probabilities": probability_results,

        "windows_analyzed": len(selected),

        "model": "XGBoost",

        "feature_importance": importance_results[:10],

        "maintenance_recommendation": recommendation,

        "message": (
            "Predicted fault category is based on the trained "
            "CWRU classification model."
        )

    }

# ============================================================
# PROGNOSML - INTELLIGENT FAULT DIAGNOSIS
# C-MAPSS | IMS | CWRU
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import joblib


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

FEATURE_DIR = PROCESSED_DIR

CMAPSS_DIAG_DIR = FEATURE_DIR / "C-MAPSS"
IMS_DIAG_DIR = FEATURE_DIR / "IMS_Bearing"
CWRU_DIAG_DIR = FEATURE_DIR / "CWRU"

FAULT_MODEL_PATH = (
    MODELS_DIR /
    "fault_diagnosis" /
    "fault_diagnosis_model.pkl"
)


# ------------------------------------------------------------
# COMPONENT / FEATURE INTERPRETATION
# ------------------------------------------------------------

def interpret_feature(feature):

    name = feature.lower()

    interpretations = {
        "rms": (
            "Overall vibration energy",
            "Increased vibration energy may indicate "
            "developing mechanical degradation."
        ),

        "kurtosis": (
            "Impact and impulsiveness",
            "High kurtosis may indicate repetitive impacts "
            "or localized bearing damage."
        ),

        "skewness": (
            "Signal asymmetry",
            "Changes may indicate an altered vibration "
            "signal distribution."
        ),

        "crest_factor": (
            "Peak-to-RMS relationship",
            "An increased value may indicate impulsive "
            "vibration behaviour."
        ),

        "peak_to_peak": (
            "Vibration amplitude range",
            "Increasing amplitude may indicate worsening "
            "vibration behaviour."
        ),

        "variance": (
            "Signal variability",
            "Increased variability may indicate unstable "
            "operating behaviour."
        ),

        "std": (
            "Signal dispersion",
            "Increasing dispersion may indicate changing "
            "equipment vibration."
        )
    }

    for key, value in interpretations.items():

        if key in name:
            return {
                "parameter": value[0],
                "interpretation": value[1]
            }

    if name.startswith("sensor_"):

        return {
            "parameter": "Engine sensor measurement",
            "interpretation": (
                "This sensor shows a change relative to "
                "its historical baseline. Its physical "
                "component cannot be identified from "
                "the sensor number alone."
            )
        }

    return {
        "parameter": "Engineered sensor feature",
        "interpretation": (
            "This feature shows a measurable change "
            "relative to its baseline."
        )
    }
# ------------------------------------------------------------
# SEVERITY CLASSIFICATION
# ------------------------------------------------------------

def classify_severity(score):

    if score >= 5:
        return "Critical"

    elif score >= 3:
        return "High"

    elif score >= 2:
        return "Moderate"

    return "Normal"


# ------------------------------------------------------------
# SENSOR TREND
# ------------------------------------------------------------

def calculate_trend(values):

    values = pd.Series(values).dropna()

    if len(values) < 5:
        return "Insufficient Data"

    recent = values.iloc[-min(10, len(values)):]

    midpoint = max(1, len(recent) // 2)

    first = recent.iloc[:midpoint].median()
    second = recent.iloc[midpoint:].median()

    if first == 0:
        difference = abs(second - first)
    else:
        difference = abs((second - first) / abs(first)) * 100

    if difference < 5:
        return "Stable"

    if second > first:
        return "Increasing"

    return "Decreasing"


# ------------------------------------------------------------
# COMMON SENSOR ANALYSIS
# ------------------------------------------------------------
# Existing imports
import pandas as pd
import numpy as np


# ADD THIS FUNCTION HERE
def _sensor_interpretation(feature):
    name = str(feature).lower()

    descriptions = {
        "rms": "RMS reflects overall vibration energy. A sustained rise can indicate increasing vibration or mechanical stress.",
        "kurtosis": "Kurtosis reflects impulsive or shock-like vibration. A rise can indicate impacts, looseness or surface irregularities.",
        "skewness": "Skewness reflects asymmetry in the signal distribution.",
        "crest_factor": "Crest factor compares peak amplitude with RMS. A rise can indicate stronger transient peaks or impacts.",
        "peak_to_peak": "Peak-to-peak amplitude measures the signal's range.",
        "std": "Standard deviation reflects signal variability.",
        "variance": "Variance reflects signal spread."
    }

    if name in descriptions:
        return descriptions[name]

    if name.startswith("sensor_"):
        return (
            "This C-MAPSS sensor records an engine operating measurement. "
            "A sustained change may indicate changing operating conditions "
            "or engine degradation. It does not identify a specific component."
        )

    return (
        "This feature has shifted from its own reference behaviour. "
        "It may reflect an evolving operating condition."
    )


def analyse_sensor_deviations(df, features, baseline_fraction=0.20):

    results = []

    for feature in features:

        values = pd.to_numeric(
            df[feature],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf], np.nan
        ).dropna().reset_index(drop=True)

        if len(values) < 8:
            continue

        # 1. Reference baseline and recent measurements
        baseline_count = max(
            5,
            int(len(values) * baseline_fraction)
        )

        baseline_count = min(
            baseline_count,
            len(values) - 5
        )

        baseline_values = values.iloc[:baseline_count]
        recent_values = values.iloc[-5:]

        baseline = float(baseline_values.median())
        current = float(recent_values.median())

        # 2. Robust baseline variation
        mad = float(
            (baseline_values - baseline).abs().median()
        )

        robust_spread = 1.4826 * mad
        std_spread = float(baseline_values.std(ddof=1))

        spread = (
            robust_spread
            if np.isfinite(robust_spread) and robust_spread > 1e-12
            else std_spread
        )

        if not np.isfinite(spread) or spread <= 1e-12:
            spread = max(abs(baseline) * 0.01, 1e-8)

        # 3. Deviation calculations
        absolute_change = current - baseline
        absolute_deviation = abs(absolute_change)

        deviation_score = absolute_deviation / spread

        if not np.isfinite(deviation_score):
            deviation_score = 0.0

        deviation_percent = (
            absolute_deviation / max(abs(baseline), 1e-8)
        ) * 100

        # 4. Recent trend
        recent_array = recent_values.to_numpy(dtype=float)
        x = np.arange(len(recent_array))

        slope = float(np.polyfit(x, recent_array, 1)[0])

        differences = np.diff(recent_array)

        positive = np.sum(differences > 0)
        negative = np.sum(differences < 0)

        trend_tolerance = max(
            abs(baseline) * 0.0001,
            spread * 0.02,
            1e-10
        )

        required_count = max(
            2,
            int(np.ceil(len(differences) * 0.60))
        )

        if slope > trend_tolerance and positive >= required_count:
            trend = "Increasing"

        elif slope < -trend_tolerance and negative >= required_count:
            trend = "Decreasing"

        else:
            trend = "Stable"

        # 5. Detect sustained change
        meaningful_change = deviation_percent >= 5

        significant_deviation = deviation_score >= 2.5

        sustained_trend = (
            trend in ["Increasing", "Decreasing"]
            and deviation_percent >= 2
        )

        is_abnormal = (
            significant_deviation
            or meaningful_change
            or sustained_trend
        )

        # 6. Severity
        if deviation_score >= 5 or deviation_percent >= 20:
            severity = "Critical"

        elif deviation_score >= 4 or deviation_percent >= 12:
            severity = "High"

        elif is_abnormal:
            severity = "Moderate"

        else:
            severity = "Normal"

        status = "Abnormal" if is_abnormal else "Normal"

        # 7. Explanation
        if is_abnormal:

            why_flagged = (
                f"{feature} changed by {deviation_percent:.6f}% "
                f"from its reference baseline. "
                f"Deviation score: {deviation_score:.2f}. "
                f"Recent trend: {trend}."
            )

        else:

            why_flagged = (
                "No significant deviation or sustained trend "
                "was detected against the selected baseline."
            )

        possible_indication = _sensor_interpretation(feature)

        results.append({

            "sensor": feature,

            "baseline": round(baseline, 6),

            "current": round(current, 6),

            "absolute_change": round(absolute_change, 6),

            "deviation_percent": round(
                float(deviation_percent), 6
            ),

            "deviation_score": round(
                float(deviation_score), 4
            ),

            "status": status,

            "severity": severity,

            "trend": trend,

            "why_flagged": why_flagged,

            "possible_indication": possible_indication,

            "interpretation": possible_indication,

            "baseline_note": (
                f"Baseline is the median of the first "
                f"{baseline_count} valid observations. "
                "It is a reference proxy, not verified healthy ground truth."
            )

        })

    results.sort(
        key=lambda item: item["deviation_score"],
        reverse=True
    )

    return results


# ============================================================
# NASA C-MAPSS FAULT LOCALIZATION
# ============================================================

def diagnose_cmapss(dataset, engine_id):

    dataset = dataset.upper()

    if dataset not in [
        "FD001", "FD002", "FD003", "FD004"
    ]:
        raise ValueError("Invalid C-MAPSS dataset.")

    file_path = (
        CMAPSS_DIAG_DIR /
        f"test_{dataset}_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"C-MAPSS file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    engine = df[
        df["unit_id"] == int(engine_id)
    ].copy()

    if engine.empty:
        raise ValueError(
            f"Engine {engine_id} not found."
        )

    engine = engine.sort_values("cycle")

    sensor_features = [
        col for col in engine.columns
        if col.startswith("sensor_")
        and col.replace("sensor_", "").isdigit()
    ]

    if not sensor_features:
        raise ValueError(
            "No sensor features found."
        )

    sensor_results = localize_sensor_faults(
        engine,
        sensor_features
    )

    suspected = [
        item for item in sensor_results
        if item["status"] == "Suspected Abnormal"
    ]

    top_sensor = (
        sensor_results[0]
        if sensor_results
        else None
    )

    condition = (
        "Potential Degradation"
        if suspected
        else "No Strong Anomaly Detected"
    )

    return {

        "dataset": dataset,

        "source": "NASA C-MAPSS",

        "equipment": f"Engine {engine_id}",

        "engine_id": int(engine_id),

        "cycle": int(engine["cycle"].iloc[-1]),

        "diagnosis_type": "Sensor-level fault localization",

        "predicted_condition": condition,

        "fault_classification_available": False,

        "fault_location": {

            "equipment": "Turbofan engine",

            "component": (
                "Component not identifiable from C-MAPSS labels"
            ),

            "sub_component": "Unknown",

            "affected_sensor": (
                top_sensor["sensor"]
                if top_sensor
                else "No sensor identified"
            ),

            "fault_type": "Potential sensor anomaly / degradation",

            "confidence": None,

            "evidence": (
                top_sensor["evidence"]
                if top_sensor
                else []
            )

        },

        "affected_component": (
            "Turbofan engine; physical component not established"
        ),

        "affected_sensor": (
            top_sensor["sensor"]
            if top_sensor
            else "No sensor identified"
        ),

        "sensor_analysis": sensor_results,

        "abnormal_sensor_count": len(suspected),

        "top_suspected_sensors": sensor_results[:5],

        "maintenance_recommendation": (
            "Inspect the highest-ranked sensors and investigate "
            "their associated engine systems. Confirm the physical "
            "component using engineering diagnostics."
        ),

        "confidence": None,

        "message": (
            "Sensors are ranked using unsupervised anomaly evidence. "
            "C-MAPSS does not provide component-level fault labels, "
            "so turbine versus compressor localization cannot be "
            "confirmed by this dataset."
        )

    }


# ============================================================
# IMS BEARING FAULT LOCALIZATION
# ============================================================

def diagnose_ims(dataset, channel=None):

    allowed = [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]

    if dataset not in allowed:
        raise ValueError("Invalid IMS dataset.")

    file_path = (
        IMS_DIAG_DIR /
        f"{dataset}_features_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"IMS file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "channel" not in df.columns:
        raise ValueError(
            "Channel column not found."
        )

    if channel is not None:

        df = df[
            df["channel"] == int(channel)
        ].copy()

        if df.empty:
            raise ValueError(
                f"Channel {channel} not found."
            )

    features = [
        col for col in [
            "rms",
            "kurtosis",
            "skewness",
            "crest_factor",
            "peak_to_peak",
            "std",
            "variance"
        ]
        if col in df.columns
    ]

    if not features:
        raise ValueError(
            "No IMS vibration features found."
        )

    all_results = []
    channel_results = []

    selected_channels = sorted(
        df["channel"].dropna().unique().tolist()
    )

    for selected_channel in selected_channels:

        channel_df = df[
            df["channel"] == selected_channel
        ].copy()

        sort_columns = []

        if "recording" in channel_df.columns:
            sort_columns.append("recording")

        if "window" in channel_df.columns:
            sort_columns.append("window")

        if sort_columns:
            channel_df = channel_df.sort_values(
                sort_columns
            )

        results = localize_sensor_faults(
            channel_df,
            features
        )

        for item in results:
            item["channel"] = int(selected_channel)

        all_results.extend(results)

        channel_results.append({

            "channel": int(selected_channel),

            "sensor_analysis": results,

            "top_suspected_feature": (
                results[0]["sensor"]
                if results
                else None
            ),

            "localization_score": (
                results[0]["localization_score"]
                if results
                else 0
            )

        })

    all_results.sort(
        key=lambda item: item["localization_score"],
        reverse=True
    )

    top = (
        all_results[0]
        if all_results
        else None
    )

    suspected = [
        item for item in all_results
        if item["status"] == "Suspected Abnormal"
    ]

    condition = (
        "Potential Bearing Degradation"
        if suspected
        else "No Strong Anomaly Detected"
    )

    return {

        "dataset": dataset,

        "source": "IMS Bearing",

        "equipment": "Bearing Assembly",

        "channel": (
            int(channel)
            if channel is not None
            else "All available channels"
        ),

        "diagnosis_type": "Bearing fault localization",

        "predicted_condition": condition,

        "fault_classification_available": False,

        "fault_location": {

            "equipment": "Bearing assembly",

            "component": "Bearing",

            "sub_component": (
                "Specific bearing defect not established"
            ),

            "affected_sensor": (
                top["sensor"]
                if top
                else "No sensor identified"
            ),

            "affected_channel": (
                top["channel"]
                if top
                else None
            ),

            "fault_type": "Potential vibration anomaly",

            "confidence": None,

            "evidence": (
                top["evidence"]
                if top
                else []
            )

        },

        "affected_component": "Bearing assembly",

        "affected_sensor": (
            top["sensor"]
            if top
            else "No sensor identified"
        ),

        "sensor_analysis": all_results,

        "channel_analysis": channel_results,

        "abnormal_sensor_count": len(suspected),

        "top_suspected_sensors": all_results[:5],

        "maintenance_recommendation": (
            "Inspect the bearing assembly and investigate the "
            "highest-ranked vibration channel and features."
        ),

        "confidence": None,

        "message": (
            "Bearing degradation indicators are ranked using "
            "vibration anomaly evidence. A specific defect such "
            "as inner-race, outer-race or ball damage requires "
            "a validated fault classifier."
        )

    }
# ------------------------------------------------------------
# BUILD DIAGNOSTIC SUMMARY
# ------------------------------------------------------------

def build_diagnostic_summary(sensor_results):

    abnormal = [
        item for item in sensor_results
        if item["status"] == "Abnormal"
    ]

    critical = [
        item for item in sensor_results
        if item["severity"] == "Critical"
    ]

    high = [
        item for item in sensor_results
        if item["severity"] == "High"
    ]

    moderate = [
        item for item in sensor_results
        if item["severity"] == "Moderate"
    ]

    if critical:

        condition = "Critical"

        summary = (
                "Large sensor deviation detected relative to the "
                "reference baseline. Prioritize inspection and "
                "verify the operating conditions."

        )

    elif high:

        condition = "High"

        summary = (
    "Significant sensor deviation detected relative to "
    "the reference baseline. Prioritize monitoring and "
    "investigation."
)

    elif moderate:

        condition = "Moderate"

        summary = (
    "Moderate sensor deviation detected. Continue "
    "monitoring and investigate persistent changes."
)

    else:

        condition = "Normal"

        summary = (
    "No significant sensor deviation detected relative "
    "to the selected reference baseline. This does not "
    "guarantee that the equipment is fault-free."
)

    return {

        "condition": condition,

        "summary": summary,

        "total_sensors": len(sensor_results),

        "abnormal_count": len(abnormal),

        "critical_count": len(critical),

        "high_count": len(high),

        "moderate_count": len(moderate),

        "normal_count": (
            len(sensor_results) - len(abnormal)
        ),

        "top_affected_features": abnormal[:5]

    }


# ------------------------------------------------------------
# MAINTENANCE RECOMMENDATIONS
# ------------------------------------------------------------

def get_diagnostic_recommendation(condition):

    recommendations = {

        "Normal": (
            "Continue routine maintenance, periodic "
            "inspection and scheduled sensor monitoring."
        ),

        "Moderate": (
            "Monitor the affected measurements, inspect "
            "equipment operating conditions and schedule "
            "preventive maintenance."
        ),

        "High": (
            "Prioritize equipment inspection. Review "
            "lubrication, mounting, alignment and operating "
            "conditions where applicable."
        ),

        "Critical": (
            "Arrange an urgent engineering inspection. "
            "Verify sensor readings and assess the "
            "equipment before continued operation."
        ),

        "Ball": (
            "Inspect rolling elements for pitting, cracks "
            "and surface wear. Review lubrication."
        ),

        "Inner_Race": (
            "Inspect the bearing inner race for localized "
            "damage and abnormal vibration."
        ),

        "Outer_Race": (
            "Inspect the bearing outer race, housing "
            "and mounting alignment."
        )

    }

    return recommendations.get(
        condition,
        recommendations["Normal"]
    )
# ============================================================
# B. NASA C-MAPSS DIAGNOSTIC ANALYSIS
# ============================================================
def diagnose_cmapss(dataset, engine_id):

    dataset = dataset.upper()

    if dataset not in ["FD001", "FD002", "FD003", "FD004"]:
        raise ValueError("Invalid C-MAPSS dataset.")

    file_path = (
        CMAPSS_DIAG_DIR /
        f"test_{dataset}_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"C-MAPSS file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    engine = df[
        df["unit_id"] == int(engine_id)
    ].copy()

    if engine.empty:
        raise ValueError(
            f"Engine {engine_id} not found."
        )

    engine = engine.sort_values("cycle")

    sensor_features = [
        col for col in engine.columns
        if col.startswith("sensor_")
        and col.replace("sensor_", "").isdigit()
    ]

    if not sensor_features:
        raise ValueError(
            "No original sensor features found."
        )

    sensor_results = analyse_sensor_deviations(
        engine,
        sensor_features
    )

    summary = build_diagnostic_summary(
        sensor_results
    )

    abnormal = [
        item for item in sensor_results
        if item["status"] == "Abnormal"
    ]

    abnormal.sort(
        key=lambda x: x["deviation_score"],
        reverse=True
    )

    top_sensor = (
        abnormal[0]["sensor"]
        if abnormal
        else "No abnormal sensor identified"
    )

    return {
        "dataset": dataset,
        "source": "NASA C-MAPSS",
        "equipment": f"Engine {engine_id}",
        "engine_id": int(engine_id),
        "cycle": int(engine["cycle"].iloc[-1]),

        "diagnosis_type": "Engine sensor diagnostic assessment",

        "predicted_condition": summary["condition"],

        "fault_classification_available": False,

        "affected_component": "Not established by C-MAPSS data",

        "fault_location": {
            "component": "Unknown",
            "location_type": (
                "Sensor-level indication only"
                if abnormal
                else "No abnormal sensor detected"
            ),
            "affected_sensor": top_sensor,
            "identified_fault": False,
            "explanation": (
                "C-MAPSS identifies engine sensor behaviour "
                "and degradation patterns. It does not provide "
                "verified turbine, compressor or bearing fault "
                "locations. An abnormal sensor must not be "
                "treated as proof of a specific component fault."
            )
        },

        "affected_sensor": top_sensor,

        "sensor_analysis": sensor_results,

        "diagnostic_summary": summary,

        "abnormal_sensor_count": summary["abnormal_count"],

        "maintenance_recommendation":
            get_diagnostic_recommendation(
                summary["condition"]
            ),

        "confidence": None,

        "message": (
            "Potential engine degradation detected from "
            "sensor behaviour. Physical fault location "
            "requires additional component-specific data."
        )
    }


# ============================================================
# C. IMS BEARING DIAGNOSTIC ANALYSIS
# ============================================================

def diagnose_ims(dataset, channel=None):

    allowed = ["1st_test", "2nd_test", "3rd_test"]

    if dataset not in allowed:
        raise ValueError("Invalid IMS dataset.")

    file_path = (
        IMS_DIAG_DIR /
        f"{dataset}_features_engineered.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"IMS file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "channel" not in df.columns:
        raise ValueError("Channel column not found in IMS dataset.")

    if channel is not None:
        df = df[df["channel"] == int(channel)].copy()

        if df.empty:
            raise ValueError(
                f"IMS channel {channel} not found."
            )

        selected_channels = [int(channel)]

    else:
        selected_channels = sorted(
            df["channel"].dropna().unique().tolist()
        )

    features = [
        col for col in [
            "rms",
            "kurtosis",
            "skewness",
            "crest_factor",
            "peak_to_peak",
            "std",
            "variance"
        ]
        if col in df.columns
    ]

    if not features:
        raise ValueError("No IMS vibration features found.")

    all_sensor_results = []
    channel_results = []

    for selected_channel in selected_channels:

        channel_df = df[
            df["channel"] == selected_channel
        ].copy()

        sort_columns = []

        if "recording" in channel_df.columns:
            sort_columns.append("recording")

        if "window" in channel_df.columns:
            sort_columns.append("window")

        if sort_columns:
            channel_df = channel_df.sort_values(sort_columns)

        sensor_results = analyse_sensor_deviations(
            channel_df,
            features
        )

        for item in sensor_results:
            item["channel"] = int(selected_channel)

        summary = build_diagnostic_summary(sensor_results)

        all_sensor_results.extend(sensor_results)

        channel_results.append({
            "channel": int(selected_channel),
            "condition": summary["condition"],
            "abnormal_count": summary["abnormal_count"],
            "critical_count": summary["critical_count"],
            "sensor_analysis": sensor_results,
            "top_affected_features": summary["top_affected_features"]
        })

    all_sensor_results.sort(
        key=lambda x: x["deviation_score"],
        reverse=True
    )

    overall_summary = build_diagnostic_summary(
        all_sensor_results
    )

    abnormal = [
        item for item in all_sensor_results
        if item["status"] == "Abnormal"
    ]

    top = abnormal[0] if abnormal else None

    affected_channel = (
        top["channel"] if top else None
    )

    affected_feature = (
        top["sensor"] if top else "No abnormal feature identified"
    )

    return {
        "dataset": dataset,
        "source": "IMS Bearing",
        "equipment": "IMS Bearing",

        "channel": (
            int(channel)
            if channel is not None
            else "All available channels"
        ),

        "diagnosis_type": "Vibration-based bearing assessment",

        "predicted_condition": overall_summary["condition"],

        "fault_classification_available": False,

        "affected_component": "Bearing",

        "fault_location": {
            "component": "Bearing",
            "location_type": (
                "Bearing vibration channel"
                if top
                else "No abnormal bearing feature detected"
            ),
            "affected_channel": affected_channel,
            "affected_feature": affected_feature,
            "identified_fault": False,
            "explanation": (
                "IMS data supports bearing-level vibration "
                "assessment and channel identification. It does "
                "not establish a verified inner-race, outer-race "
                "or rolling-element defect from these features alone."
            )
        },

        "affected_sensor": affected_feature,

        "sensor_analysis": all_sensor_results,

        "channel_analysis": channel_results,

        "diagnostic_summary": overall_summary,

        "abnormal_sensor_count": overall_summary["abnormal_count"],

        "maintenance_recommendation":
            get_diagnostic_recommendation(
                overall_summary["condition"]
            ),

        "confidence": None,

        "message": (
            "IMS identifies abnormal bearing vibration indicators "
            "and the associated channel. The exact physical defect "
            "requires engineering verification."
        )
    }
# ============================================================
# D. CWRU SUPERVISED FAULT CLASSIFICATION
# ============================================================

def diagnose_cwru(filename):

    if not filename.lower().endswith(".mat"):

        raise ValueError(
            "Please provide a valid CWRU MAT filename."
        )

    if "/" in filename or "\\" in filename:

        raise ValueError(
            "Only a dataset filename is accepted."
        )

    if not FAULT_MODEL_PATH.exists():

        raise FileNotFoundError(
            "CWRU fault diagnosis model not found."
        )

    file_path = (
        CWRU_DIAG_DIR /
        "CWRU_engineered.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            "CWRU engineered dataset not found."
        )

    saved = joblib.load(FAULT_MODEL_PATH)

    df = pd.read_csv(file_path)

    selected = df[
        df["filename"].astype(str).str.endswith(filename)
    ].copy()

    if selected.empty:

        raise ValueError(
            f"CWRU recording not found: {filename}"
        )

    features = saved["feature_columns"]

    missing = [
        feature for feature in features
        if feature not in selected.columns
    ]

    if missing:

        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = selected[features].replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    model = saved["model"]

    probabilities = model.predict_proba(X)

    average_probabilities = probabilities.mean(
        axis=0
    )

    classes = model.classes_

    id_to_label = saved["id_to_label"]

    probability_results = {}

    for class_id, probability in zip(
        classes,
        average_probabilities
    ):

        label = str(
            id_to_label[int(class_id)]
        )

        probability_results[label] = round(
            float(probability) * 100,
            2
        )

    predicted_id = int(
        classes[np.argmax(average_probabilities)]
    )

    predicted_fault = str(
        id_to_label[predicted_id]
    )

    component_mapping = {

        "Normal":
            "No specific bearing fault identified",

        "Ball":
            "Rolling elements / bearing balls",

        "Inner_Race":
            "Bearing inner race",

        "Outer_Race":
            "Bearing outer race"

    }

    component = component_mapping.get(
        predicted_fault,
        "Unknown component"
    )

    # Extract model feature importance.
    importance_results = []

    classifier = (
        model.named_steps["classifier"]
        if hasattr(model, "named_steps")
        and "classifier" in model.named_steps
        else model
    )

    if hasattr(classifier, "feature_importances_"):

        importances = classifier.feature_importances_

        importance_results = [

            {
                "feature": feature,

                "importance": round(
                    float(importance),
                    6
                )

            }

            for feature, importance in zip(
                features,
                importances
            )

        ]

        importance_results.sort(
            key=lambda x: x["importance"],
            reverse=True
        )

    return {

        "dataset": "CWRU",

        "source": "CWRU Bearing",

        "filename": filename,

        "diagnosis_type":
            "Supervised bearing fault classification",

        "predicted_condition": predicted_fault,

        "predicted_fault": predicted_fault,

        "affected_component": component,

"fault_location": {
    "component": "Bearing",
    "specific_location": component,
    "fault_type": predicted_fault,
    "identified_fault": predicted_fault != "Normal",
    "confidence": round(
        float(np.max(average_probabilities)) * 100,
        2
    ),
    "explanation": (
        f"The trained CWRU model classified this recording "
        f"as {predicted_fault}, indicating: {component}."
    )
},

        "fault_classification_available": True,

        "confidence": round(
            float(np.max(average_probabilities)) * 100,
            2
        ),

        "fault_probabilities": probability_results,

        "windows_analyzed": len(selected),

        "model": saved.get(
            "model_name",
            "Saved fault classifier"
        ),

        "feature_importance": importance_results[:10],

        "maintenance_recommendation":
            get_diagnostic_recommendation(
                predicted_fault
            ),

        "message": (
            "Fault category predicted using the trained "
            "CWRU bearing classification model. Feature "
            "importance is global model importance, "
            "not a recording-specific causal explanation."
        )

    }
# ============================================================
# MAIN DIAGNOSIS FUNCTION
# ============================================================

def predict_fault_diagnosis(
    dataset,
    filename=None,
    engine_id=None,
    channel=None
):

    dataset = dataset.strip().lower()

    # C-MAPSS
    if dataset in [
        "fd001",
        "fd002",
        "fd003",
        "fd004"
    ]:

        if engine_id is None:

            raise ValueError(
                "Engine ID is required for C-MAPSS."
            )

        return diagnose_cmapss(
            dataset.upper(),
            engine_id
        )

    # IMS
    if dataset in [
        "1st_test",
        "2nd_test",
        "3rd_test"
    ]:

        return diagnose_ims(
            dataset,
            channel
        )

    # CWRU
    if dataset in [
        "cwru",
        "cwru_bearing"
    ]:

        if not filename:

            raise ValueError(
                "CWRU filename is required."
            )

        return diagnose_cwru(filename)

    raise ValueError(
        "Invalid dataset. Select FD001-FD004, "
        "IMS 1st_test-3rd_test or CWRU."
    )