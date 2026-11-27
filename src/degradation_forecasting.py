from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------- PATHS / SETTINGS ----------------
ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIR = ROOT / "data" / "processed" / "feature_engineered"
CMAPSS_DIR = FEATURE_DIR / "C-MAPSS"
IMS_DIR = FEATURE_DIR / "IMS_Bearing"
CWRU_DIR = FEATURE_DIR / "CWRU"
OUTPUT_DIR = ROOT / "models" / "unified_degradation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 20
MIN_POINTS = 8
BASELINE_FRACTION = 0.20
CMAPSS_DATASETS = ["FD001", "FD002", "FD003", "FD004"]
IMS_DATASETS = ["1st_test", "2nd_test", "3rd_test"]


def slug(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))


def forecast(values):
    """Exploratory short-horizon linear trend; not a failure-time model."""
    values = pd.to_numeric(pd.Series(values), errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if len(values) < MIN_POINTS:
        return None, "insufficient_sequential_points"
    recent = values[-min(30, len(values)):]
    x = np.arange(len(recent)).reshape(-1, 1)
    model = LinearRegression().fit(x, recent)
    future_x = np.arange(len(recent), len(recent) + HORIZON).reshape(-1, 1)
    return np.maximum(model.predict(future_x), 0), "linear_trend_recent_30"


def condition_from_baseline(current, baseline):
    if not np.isfinite(current) or not np.isfinite(baseline) or baseline <= 0:
        return "Unknown", None, None
    warning = float(baseline * 1.5)
    critical = float(baseline * 2.0)
    if current >= critical:
        condition = "Critical"
    elif current >= warning:
        condition = "Warning"
    else:
        condition = "Normal"
    return condition, warning, critical


def export_result(source, dataset, item, indicator_name, values, baseline,
                  predictions, method, extra=None):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    current = float(values[-1]) if len(values) else None
    baseline = float(baseline) if np.isfinite(baseline) else None
    condition, warning, critical = condition_from_baseline(
        current if current is not None else np.nan,
        baseline if baseline is not None else np.nan
    )

    history = pd.DataFrame({
        "time_index": np.arange(len(values)),
        "indicator": values
    })

    if predictions is None:
        future = pd.DataFrame(columns=["time_index", "predicted_indicator"])
        forecast_values = []
        forecast_method = "none"
        forecast_status = "Not generated: insufficient sequential observations."
    else:
        future = pd.DataFrame({
            "time_index": np.arange(len(values), len(values) + len(predictions)),
            "predicted_indicator": predictions
        })
        forecast_values = [float(x) for x in predictions]
        forecast_method = method
        forecast_status = "Exploratory short-horizon trend estimate."

    result = {
        "source": source,
        "dataset": dataset,
        "item": str(item),
        "indicator_name": indicator_name,
        "current_value": current,
        "baseline": baseline,
        "warning_threshold": warning,
        "critical_threshold": critical,
        "current_condition": condition,
        "forecast_horizon": len(forecast_values),
        "forecast_method": forecast_method,
        "forecast_status": forecast_status,
        "forecast_values": forecast_values,
        "interpretation": (
            "Warning and critical values are heuristic baseline multipliers "
            "(1.5x and 2.0x), not validated engineering failure limits."
        )
    }
    if extra:
        result.update(extra)

    name = slug(f"{source}_{dataset}_{item}")
    history_path = OUTPUT_DIR / f"{name}_history.csv"
    forecast_path = OUTPUT_DIR / f"{name}_forecast.csv"
    plot_path = OUTPUT_DIR / f"{name}_trend.png"
    json_path = OUTPUT_DIR / f"{name}_result.json"

    history.to_csv(history_path, index=False)
    if not future.empty:
        future.to_csv(forecast_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    plt.figure(figsize=(12, 6))
    plt.plot(history["time_index"], history["indicator"], label="Observed")
    if not future.empty:
        plt.plot(future["time_index"], future["predicted_indicator"],
                 "--", label=f"Forecast ({forecast_method})")
    if baseline is not None:
        plt.axhline(baseline, linestyle=":", label="Baseline")
    if warning is not None:
        plt.axhline(warning, linestyle=":", label="Warning screening level")
        plt.axhline(critical, linestyle=":", label="Critical screening level")
    plt.title(f"{source} | {dataset} | {item}")
    plt.xlabel("Sequential observation index")
    plt.ylabel(indicator_name)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()

    print(f"{source} {dataset} {item}: current={current}, condition={condition}, "
          f"forecast_points={len(forecast_values)}")
    print(f"  Saved: {json_path.name}")
    return result


# ---------------- NASA C-MAPSS ----------------
def process_cmapss():
    print("\\n========== NASA C-MAPSS ==========")
    for fd in CMAPSS_DATASETS:
        path = CMAPSS_DIR / f"test_{fd}_engineered.csv"
        if not path.exists():
            print(f"Skipping {fd}: not found: {path}")
            continue

        df = pd.read_csv(path)
        if not {"unit_id", "cycle"}.issubset(df.columns):
            print(f"Skipping {fd}: unit_id/cycle columns missing.")
            continue

        # Keep only original sensor_N columns, not lag/rolling derivatives.
        sensors = [
            c for c in df.columns
            if c.startswith("sensor_") and c.removeprefix("sensor_").isdigit()
        ]
        if not sensors:
            print(f"Skipping {fd}: original sensor columns not found.")
            continue

        df = df.sort_values(["unit_id", "cycle"])
        count = 0
        for unit, engine in df.groupby("unit_id", sort=True):
            engine = engine.sort_values("cycle").reset_index(drop=True)
            usable = [
                c for c in sensors
                if pd.to_numeric(engine[c], errors="coerce").notna().sum() >= MIN_POINTS
            ]
            if not usable:
                continue

            base_n = max(3, int(np.ceil(len(engine) * BASELINE_FRACTION)))
            baseline_block = engine.loc[:base_n - 1, usable].apply(
                pd.to_numeric, errors="coerce"
            )
            means = baseline_block.mean()
            scales = baseline_block.std()
            full_scales = engine[usable].apply(pd.to_numeric, errors="coerce").std()
            scales = scales.where(scales > 0, full_scales).fillna(1.0).replace(0, 1.0)

            sensor_values = engine[usable].apply(pd.to_numeric, errors="coerce")
            # Composite indicator: mean absolute standardized change from
            # the engine's initial operating baseline.
            indicator = (
                sensor_values.subtract(means).divide(scales).abs().mean(axis=1)
                .replace([np.inf, -np.inf], np.nan)
                .interpolate(limit_direction="both").fillna(0).to_numpy()
            )
            baseline = float(np.median(indicator[:base_n]))
            predictions, method = forecast(indicator)

            export_result(
                "C-MAPSS", fd, f"engine_{unit}",
                "mean_absolute_standardized_sensor_change",
                indicator, max(baseline, 1e-9), predictions, method,
                extra={
                    "engine_id": int(unit),
                    "sensor_count": len(usable),
                    "cycle_start": int(engine["cycle"].min()),
                    "cycle_end": int(engine["cycle"].max()),
                    "rul_used_for_indicator": False,
                    "caveat": "Trend is a sensor-change indicator, not a direct RUL prediction."
                }
            )
            count += 1
        print(f"{fd}: processed {count} engine trajectories.")


# ---------------- IMS BEARING ----------------
def process_ims():
    print("\\n========== IMS BEARING ==========")
    for dataset in IMS_DATASETS:
        candidates = list(IMS_DIR.glob(f"*{dataset}*engineered*.csv"))
        if not candidates:
            print(f"Skipping IMS {dataset}: engineered CSV not found.")
            continue

        df = pd.read_csv(candidates[0])
        required = {"recording", "channel", "rms"}
        if not required.issubset(df.columns):
            print(f"Skipping IMS {dataset}: missing columns {required - set(df.columns)}")
            continue

        trend = df.groupby(["recording", "channel"], as_index=False)["rms"].median()
        channels = sorted(trend["channel"].dropna().unique())
        if not channels:
            print(f"Skipping IMS {dataset}: no channels.")
            continue

        # Retain existing behaviour: analyse the first available channel.
        channel = channels[0]
        series = trend[trend["channel"] == channel].sort_values("recording")
        values = pd.to_numeric(series["rms"], errors="coerce").dropna().to_numpy()
        if len(values) < 3:
            print(f"Skipping IMS {dataset}: too few recordings.")
            continue

        base_n = max(3, int(np.ceil(len(values) * BASELINE_FRACTION)))
        baseline = float(np.median(values[:base_n]))
        predictions, method = forecast(values)

        export_result(
            "IMS", dataset, f"channel_{channel}", "vibration_rms",
            values, baseline, predictions, method,
            extra={
                "selected_channel": str(channel),
                "recording_count": int(len(values)),
                "source_file": candidates[0].name
            }
        )


# ---------------- CWRU BEARING ----------------
def process_cwru():
    print("\\n========== CWRU BEARING ==========")
    path = CWRU_DIR / "CWRU_engineered.csv"
    if not path.exists():
        print(f"Skipping CWRU: not found: {path}")
        return

    df = pd.read_csv(path)
    if "rms" not in df.columns:
        print("Skipping CWRU: rms feature missing.")
        return

    # Do not combine separate recordings. Use file/recording identity.
    id_col = next(
        (c for c in ["filename", "source_file", "source_file_id", "recording"]
         if c in df.columns),
        None
    )
    if id_col is None:
        print("CWRU: no recording identifier; cannot create per-recording time series.")
        print("Available columns:", df.columns.tolist())
        return

    group_cols = [id_col]
    if "channel" in df.columns:
        group_cols.append("channel")
    sort_cols = group_cols + (["window"] if "window" in df.columns else [])
    df = df.sort_values(sort_cols)

    processed = 0
    for keys, group in df.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        group = group.reset_index(drop=True)
        values = pd.to_numeric(group["rms"], errors="coerce").dropna().to_numpy()
        if len(values) < 3:
            continue

        base_n = max(3, int(np.ceil(len(values) * BASELINE_FRACTION)))
        baseline = float(np.median(values[:base_n]))
        predictions, method = forecast(values)
        label = str(group["label"].iloc[0]) if "label" in group.columns else "Unknown"
        item = "_".join(str(v) for v in keys)

        export_result(
            "CWRU", "CWRU_engineered", item, "window_vibration_rms",
            values, baseline, predictions, method,
            extra={
                "recording_id": item,
                "fault_label": label,
                "window_count": int(len(values)),
                "caveat": (
                    "CWRU is primarily labelled fault-diagnosis data, not a continuous "
                    "run-to-failure timeline. Any within-recording trend is exploratory "
                    "and is not a time-to-failure prediction."
                )
            }
        )
        processed += 1
    print(f"CWRU: processed {processed} recording/channel sequences.")


# ---------------- RUN ALL DATA SOURCES ----------------
def main():
    print("=" * 70)
    print("PROGNOSML - UNIFIED DEGRADATION / CONDITION ANALYSIS")
    print("=" * 70)
    process_cmapss()
    process_ims()
    process_cwru()
    print("\\nProcessing completed.")
    print("Output directory:", OUTPUT_DIR)
    print("Outputs: JSON result, historical CSV, optional forecast CSV and PNG.")
    print("NOTE: FastAPI/frontend must read these JSON results to display them.")


if __name__ == "__main__":
    main()
