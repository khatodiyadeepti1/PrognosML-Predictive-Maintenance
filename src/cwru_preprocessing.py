import numpy as np
import pandas as pd

from pathlib import Path
from scipy.io import loadmat
from scipy.stats import skew, kurtosis


# ==========================================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "CWRU"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "CWRU"

REPORT_DIR = PROCESSED_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 2048

FEATURE_COLUMNS = [
    "mean",
    "std",
    "variance",
    "rms",
    "skewness",
    "kurtosis",
    "peak_to_peak",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_energy",
    "spectral_entropy"
]


# ==========================================================
# 2. FAULT LABEL EXTRACTION
# ==========================================================

def get_fault_label(file_path):

    path_parts = [part.upper() for part in file_path.parts]
    filename = file_path.stem.upper()

    if "NORMAL" in path_parts or filename.startswith("N"):
        return "Normal"

    if "IR" in path_parts or filename.startswith("IR"):
        return "Inner_Race"

    if "OR" in path_parts or filename.startswith("OR"):
        return "Outer_Race"

    if "B" in path_parts or filename.startswith("B"):
        return "Ball"

    return "Unknown"


# ==========================================================
# 3. SAMPLING FREQUENCY
# ==========================================================

def get_sampling_frequency(file_path):

    folders = [part.lower() for part in file_path.parts]

    if any("48k" in folder for folder in folders):
        return 48000

    return 12000


# ==========================================================
# 4. STATISTICAL FEATURE EXTRACTION
# ==========================================================

def extract_statistical_features(signal):

    mean_value = np.mean(signal)

    abs_signal = np.abs(signal)

    rms = np.sqrt(np.mean(signal ** 2))

    peak = np.max(abs_signal)

    mean_absolute = np.mean(abs_signal)

    mean_sqrt = np.mean(np.sqrt(abs_signal))

    shape_factor = (
        rms / mean_absolute
        if mean_absolute != 0 else 0
    )

    impulse_factor = (
        peak / mean_absolute
        if mean_absolute != 0 else 0
    )

    clearance_factor = (
        peak / (mean_sqrt ** 2)
        if mean_sqrt != 0 else 0
    )

    return {
        "mean": mean_value,
        "std": np.std(signal),
        "variance": np.var(signal),
        "rms": rms,
        "skewness": skew(signal),
        "kurtosis": kurtosis(signal),
        "peak_to_peak": np.ptp(signal),
        "crest_factor": peak / rms if rms != 0 else 0,
        "shape_factor": shape_factor,
        "impulse_factor": impulse_factor,
        "clearance_factor": clearance_factor
    }


# ==========================================================
# 5. FREQUENCY-DOMAIN FEATURE EXTRACTION
# ==========================================================

def extract_frequency_features(signal, sampling_frequency):

    # Remove DC component
    signal = signal - np.mean(signal)

    # Apply FFT
    fft_values = np.fft.rfft(signal)

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1 / sampling_frequency
    )

    magnitude = np.abs(fft_values)

    # Power spectrum
    power = magnitude ** 2

    total_power = np.sum(power)

    if total_power == 0:

        return {
            "dominant_frequency": 0,
            "spectral_centroid": 0,
            "spectral_bandwidth": 0,
            "spectral_energy": 0,
            "spectral_entropy": 0
        }

    # Normalize power
    probability = power / total_power

    # Dominant frequency
    dominant_frequency = frequencies[np.argmax(power)]

    # Spectral centroid
    centroid = np.sum(frequencies * probability)

    # Spectral bandwidth
    bandwidth = np.sqrt(
        np.sum(
            ((frequencies - centroid) ** 2) * probability
        )
    )

    # Spectral entropy
    nonzero_probability = probability[probability > 0]

    entropy = -np.sum(
        nonzero_probability *
        np.log2(nonzero_probability)
    )

    return {
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_energy": total_power,
        "spectral_entropy": entropy
    }


# ==========================================================
# 6. PROCESS CWRU DATASET
# ==========================================================

def process_cwru():

    print("\nCWRU PREPROCESSING STARTED")
    print("=" * 60)

    mat_files = sorted(RAW_DIR.rglob("*.mat"))

    print("Total MAT files found:", len(mat_files))

    if not mat_files:
        print("No MAT files found. Check the raw directory.")
        return

    all_features = []
    quality_report = []

    successful = 0
    failed = 0

    # ======================================================
    # 7. READ MAT FILES
    # ======================================================

    for file_number, file_path in enumerate(mat_files, start=1):

        try:

            mat_data = loadmat(file_path)

            # Find vibration signal variables
            de_key = next(
                (key for key in mat_data if "_DE_time" in key),
                None
            )

            fe_key = next(
                (key for key in mat_data if "_FE_time" in key),
                None
            )

            rpm_key = next(
                (key for key in mat_data if "RPM" in key),
                None
            )

            if de_key is None and fe_key is None:
                raise ValueError("No vibration signal found.")

            rpm = (
                float(np.asarray(mat_data[rpm_key]).squeeze())
                if rpm_key else np.nan
            )

            label = get_fault_label(file_path)

            sampling_frequency = get_sampling_frequency(file_path)

            signals = {}

            if de_key:
                signals["DE"] = np.asarray(
                    mat_data[de_key]
                ).flatten()

            if fe_key:
                signals["FE"] = np.asarray(
                    mat_data[fe_key]
                ).flatten()

            extracted_windows = 0
            removed_samples = 0

            # ==================================================
            # 8. SIGNAL CLEANING AND WINDOWING
            # ==================================================

            for channel, signal in signals.items():

                signal = np.asarray(signal, dtype=float)

                # Replace infinite values
                signal[~np.isfinite(signal)] = np.nan

                # Remove invalid samples
                original_length = len(signal)

                signal = signal[~np.isnan(signal)]

                removed_samples += original_length - len(signal)

                if len(signal) < WINDOW_SIZE:
                    continue

                number_of_windows = len(signal) // WINDOW_SIZE

                for window_number in range(number_of_windows):

                    start = window_number * WINDOW_SIZE
                    end = start + WINDOW_SIZE

                    window = signal[start:end]

                    # Statistical features
                    statistical = extract_statistical_features(window)

                    # Frequency-domain features
                    frequency = extract_frequency_features(
                        window,
                        sampling_frequency
                    )

                    features = {
                        **statistical,
                        **frequency
                    }

                    features["filename"] = file_path.name
                    features["dataset_folder"] = file_path.parent.name
                    features["channel"] = channel
                    features["window"] = window_number + 1
                    features["sampling_frequency"] = sampling_frequency
                    features["rpm"] = rpm
                    features["label"] = label

                    all_features.append(features)

                    extracted_windows += 1

            if extracted_windows == 0:
                raise ValueError("No complete valid windows extracted.")

            successful += 1

            quality_report.append({
                "filename": file_path.name,
                "status": "Success",
                "label": label,
                "windows_extracted": extracted_windows,
                "invalid_samples_removed": removed_samples
            })

        except Exception as error:

            failed += 1

            quality_report.append({
                "filename": file_path.name,
                "status": f"Failed: {error}",
                "label": get_fault_label(file_path),
                "windows_extracted": 0,
                "invalid_samples_removed": 0
            })

        # Progress update
        if file_number % 20 == 0 or file_number == len(mat_files):

            print(
                f"Processed {file_number}/{len(mat_files)} | "
                f"Successful: {successful} | Failed: {failed}"
            )

    # ======================================================
    # 9. SAVE AND CLEAN FEATURE DATA
    # ======================================================

    if not all_features:

        print("No features extracted.")
        return

    df = pd.DataFrame(all_features)

    print("\nOriginal feature dataset shape:", df.shape)

    # Check missing values
    print("\nMissing values before cleaning:")
    print(df[FEATURE_COLUMNS].isnull().sum())

    # Replace infinite values
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    before_cleaning = len(df)

    # Remove rows with invalid feature values
    df.dropna(
        subset=FEATURE_COLUMNS,
        inplace=True
    )

    removed_rows = before_cleaning - len(df)

    print("\nInvalid feature rows removed:", removed_rows)

    # Save processed features
    output_file = PROCESSED_DIR / "CWRU_features.csv"

    df.to_csv(output_file, index=False)

    print("\nProcessed dataset saved:", output_file)

    # ======================================================
    # 10. DUPLICATE ANALYSIS
    # ======================================================

    duplicate_count = df.duplicated(
        subset=FEATURE_COLUMNS
    ).sum()

    print("\nDuplicate feature rows:", duplicate_count)

    # Do not automatically delete duplicates.
    # Identical feature vectors can occur in different recordings.

    # ======================================================
    # 11. CONSTANT FEATURE ANALYSIS
    # ======================================================

    constant_features = [
        column
        for column in FEATURE_COLUMNS
        if df[column].nunique() <= 1
    ]

    print("\nConstant features:", constant_features)

    # ======================================================
    # 12. OUTLIER ANALYSIS
    # ======================================================

    outlier_report = []

    for feature in FEATURE_COLUMNS:

        Q1 = df[feature].quantile(0.25)
        Q3 = df[feature].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[feature] < lower_limit) |
            (df[feature] > upper_limit)
        ]

        outlier_report.append({
            "feature": feature,
            "minimum": df[feature].min(),
            "maximum": df[feature].max(),
            "mean": df[feature].mean(),
            "std": df[feature].std(),
            "outlier_count": len(outliers),
            "outlier_percentage": len(outliers) / len(df) * 100
        })

    outlier_df = pd.DataFrame(outlier_report)

    outlier_df.to_csv(
        REPORT_DIR / "CWRU_outlier_report.csv",
        index=False
    )

    print("\nOutlier analysis completed.")

    # ======================================================
    # 13. CORRELATION ANALYSIS
    # ======================================================

    correlation_matrix = df[FEATURE_COLUMNS].corr(method="pearson")

    correlation_matrix.to_csv(
        REPORT_DIR / "CWRU_correlation_matrix.csv"
    )

    print("\nCorrelation matrix saved.")

    # Identify highly correlated feature pairs
    high_correlation = []

    for i in range(len(FEATURE_COLUMNS)):

        for j in range(i + 1, len(FEATURE_COLUMNS)):

            feature1 = FEATURE_COLUMNS[i]
            feature2 = FEATURE_COLUMNS[j]

            correlation_value = correlation_matrix.loc[
                feature1, feature2
            ]

            if abs(correlation_value) >= 0.90:

                high_correlation.append({
                    "feature_1": feature1,
                    "feature_2": feature2,
                    "correlation": correlation_value
                })

    high_corr_df = pd.DataFrame(high_correlation)

    high_corr_df.to_csv(
        REPORT_DIR / "CWRU_high_correlations.csv",
        index=False
    )

    print("\nHighly correlated feature pairs:")
    print(high_corr_df if not high_corr_df.empty else "None found")

    # ======================================================
    # 14. SAVE QUALITY REPORT
    # ======================================================

    quality_df = pd.DataFrame(quality_report)

    quality_df.to_csv(
        REPORT_DIR / "CWRU_quality_report.csv",
        index=False
    )

    # ======================================================
    # 15. FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 60)
    print("CWRU PREPROCESSING COMPLETED")
    print("=" * 60)

    print("Total MAT files:", len(mat_files))
    print("Successful files:", successful)
    print("Failed files:", failed)

    print("\nFinal dataset shape:", df.shape)

    print("\nClass distribution:")
    print(df["label"].value_counts())

    print("\nChannel distribution:")
    print(df["channel"].value_counts())

    print("\nSaved files:")
    print("- CWRU_features.csv")
    print("- CWRU_quality_report.csv")
    print("- CWRU_outlier_report.csv")
    print("- CWRU_correlation_matrix.csv")
    print("- CWRU_high_correlations.csv")


# ==========================================================
# 16. EXECUTION
# ==========================================================

if __name__ == "__main__":

    process_cwru()



