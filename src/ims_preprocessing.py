import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt

# ==========================================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "IMS_Bearing"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "IMS_Bearing"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Each window contains 2048 vibration samples
WINDOW_SIZE = 2048
 # Process all three IMS datasets
DATASETS = ["1st_test", "2nd_test", "3rd_test"]


# ==========================================================
# 2. FEATURE EXTRACTION FUNCTION
# ==========================================================

def extract_features(signal):

    mean_value = np.mean(signal)

    std_value = np.std(signal)

    variance_value = np.var(signal)

    rms_value = np.sqrt(np.mean(signal ** 2))

    peak_to_peak = np.max(signal) - np.min(signal)

    peak_amplitude = np.max(np.abs(signal))

    # Avoid division by zero
    crest_factor = (
        peak_amplitude / rms_value
        if rms_value != 0
        else 0
    )

    skewness_value = skew(signal)

    kurtosis_value = kurtosis(signal)

    return {
        "mean": mean_value,
        "std": std_value,
        "variance": variance_value,
        "rms": rms_value,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "skewness": skewness_value,
        "kurtosis": kurtosis_value
    }


# ==========================================================
# 3. PROCESS ONE IMS DATASET
# ==========================================================

def process_dataset(dataset_name):

    print("\n" + "=" * 60)
    print(f"PROCESSING DATASET: {dataset_name}")
    print("=" * 60)

    dataset_dir = RAW_DIR / dataset_name

    if not dataset_dir.exists():
        print(f"Folder not found: {dataset_dir}")
        return

    # Search recursively because recordings may be nested
    files = sorted([
        file for file in dataset_dir.rglob("*")
        if file.is_file()
        and not file.name.startswith(".")
        and "__MACOSX" not in str(file)
        and file.name.lower() != "readme"
    ])

    print(f"Total recordings found: {len(files)}")

    if len(files) == 0:
        print("No recordings found.")
        return

    all_features = []

    quality_records = []

    successful_files = 0
    failed_files = 0

    # ======================================================
    # 4. READ EACH RECORDING
    # ======================================================

    for file_number, file_path in enumerate(files, start=1):

        try:

            # IMS files contain whitespace-separated values
            data = pd.read_csv(
                file_path,
                sep=r"\s+",
                header=None,
                engine="python"
            )

            # Convert all columns to numeric
            data = data.apply(pd.to_numeric, errors="coerce")

            # Replace infinite values
            data = data.replace([np.inf, -np.inf], np.nan)

            original_rows = len(data)

            # Count rows containing invalid values
            invalid_rows = data.isna().any(axis=1).sum()

            # Remove rows containing invalid values
            data = data.dropna()

            valid_rows = len(data)

            # Convert to NumPy array
            signal_data = data.to_numpy(dtype=float)

            # Skip empty or invalid recordings
            if signal_data.size == 0:
                raise ValueError("Recording contains no valid numeric data.")

            number_of_channels = signal_data.shape[1]

            if number_of_channels == 0:
                raise ValueError("No signal channels found.")

            # Number of complete windows
            number_of_windows = len(signal_data) // WINDOW_SIZE

            if number_of_windows == 0:
                raise ValueError("Recording is shorter than one window.")

            # ==================================================
            # 5. WINDOWING AND FEATURE EXTRACTION
            # ==================================================

            for window_number in range(number_of_windows):

                start = window_number * WINDOW_SIZE
                end = start + WINDOW_SIZE

                window_data = signal_data[start:end]

                # Extract features separately for each channel
                for channel_number in range(number_of_channels):

                    signal = window_data[:, channel_number]

                    features = extract_features(signal)

                    features["dataset"] = dataset_name
                    features["recording"] = file_path.name
                    features["window"] = window_number + 1
                    features["channel"] = channel_number + 1

                    all_features.append(features)

            successful_files += 1

            quality_records.append({
                "recording": file_path.name,
                "original_rows": original_rows,
                "valid_rows": valid_rows,
                "invalid_rows": invalid_rows,
                "channels": number_of_channels,
                "windows": number_of_windows,
                "status": "Success"
            })

        except Exception as error:

            failed_files += 1

            quality_records.append({
                "recording": file_path.name,
                "original_rows": 0,
                "valid_rows": 0,
                "invalid_rows": 0,
                "channels": 0,
                "windows": 0,
                "status": f"Failed: {error}"
            })

        # Progress update every 100 recordings
        if file_number % 100 == 0 or file_number == len(files):

            print(
                f"Processed {file_number}/{len(files)} recordings | "
                f"Successful: {successful_files} | "
                f"Failed: {failed_files}"
            )

    # ======================================================
    # 6. SAVE PROCESSED FEATURES
    # ======================================================

    if all_features:

        features_df = pd.DataFrame(all_features)

        output_file = (
            PROCESSED_DIR / f"{dataset_name}_features.csv"
        )

        features_df.to_csv(output_file, index=False)

        print("\nFeature extraction completed.")

        print(f"Total feature rows: {len(features_df)}")

        print(f"Total columns: {len(features_df.columns)}")

        print(f"Saved to: {output_file}")

        print("\nFeature preview:")

        print(features_df.head())

    else:

        print("\nNo features were extracted.")

    # ======================================================
    # 7. SAVE DATA QUALITY REPORT
    # ======================================================

    quality_df = pd.DataFrame(quality_records)

    quality_file = (
        PROCESSED_DIR / f"{dataset_name}_quality_report.csv"
    )

    quality_df.to_csv(quality_file, index=False)

    print("\nDATA QUALITY SUMMARY")

    print(f"Total recordings: {len(files)}")
    print(f"Successful recordings: {successful_files}")
    print(f"Failed recordings: {failed_files}")

    print(f"Quality report saved to: {quality_file}")


# ==========================================================
# 8. PROCESS ALL THREE IMS DATASETS
# ==========================================================

if __name__ == "__main__":

    print("\nIMS BEARING DATA PREPROCESSING STARTED")

    for dataset in DATASETS:

        process_dataset(dataset)

    print("\n" + "=" * 60)
    print("ALL IMS DATASETS PROCESSED")
    print("=" * 60)

import numpy as np
import pandas as pd

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "IMS_Bearing"

DATASETS = ["1st_test", "2nd_test", "3rd_test"]

FEATURE_COLUMNS = [
    "mean",
    "std",
    "variance",
    "rms",
    "peak_to_peak",
    "crest_factor",
    "skewness",
    "kurtosis"
]


def clean_dataset(dataset):

    print("\n" + "=" * 50)
    print(f"CLEANING: {dataset}")
    print("=" * 50)

    input_file = DATA_DIR / f"{dataset}_features.csv"

    if not input_file.exists():
        print("Feature file not found:", input_file)
        return

    df = pd.read_csv(input_file)

    print("\nOriginal shape:", df.shape)

    # 1. Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # 2. Convert feature columns to numeric
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # 3. Replace infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # 4. Remove rows with invalid feature values
    before = len(df)

    df.dropna(subset=FEATURE_COLUMNS, inplace=True)

    removed_rows = before - len(df)

    # 5. Check duplicate rows
    duplicate_count = df.duplicated().sum()

    # 6. Check constant feature columns
    constant_features = [
        column
        for column in FEATURE_COLUMNS
        if df[column].nunique() <= 1
    ]

    # 7. Save cleaned dataset
    output_file = DATA_DIR / f"{dataset}_features_cleaned.csv"

    df.to_csv(output_file, index=False)

    print("\nCLEANING SUMMARY")
    print("Rows before cleaning:", before)
    print("Invalid rows removed:", removed_rows)
    print("Duplicate rows found:", duplicate_count)
    print("Constant features:", constant_features)
    print("Rows after cleaning:", len(df))
    print("Final shape:", df.shape)
    print("Saved to:", output_file)


if __name__ == "__main__":

    for dataset in DATASETS:
        clean_dataset(dataset)

    print("\nALL IMS FEATURE DATASETS CLEANED.")

# ==========================================================
# IMS FEATURE VALIDATION AND OUTLIER ANALYSIS
# ==========================================================

IMS_DIR = PROJECT_ROOT / "data" / "processed" / "IMS_Bearing"

REPORT_DIR = IMS_DIR / "validation_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["1st_test", "2nd_test", "3rd_test"]

FEATURE_COLUMNS = [
    "mean",
    "std",
    "variance",
    "rms",
    "peak_to_peak",
    "crest_factor",
    "skewness",
    "kurtosis"
]


for dataset in DATASETS:

    print("\n" + "=" * 50)
    print(f"VALIDATING: {dataset}")
    print("=" * 50)

    file_path = IMS_DIR / f"{dataset}_features_cleaned.csv"

    df = pd.read_csv(file_path)

    report = []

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

        report.append({
            "feature": feature,
            "minimum": df[feature].min(),
            "maximum": df[feature].max(),
            "mean": df[feature].mean(),
            "median": df[feature].median(),
            "std": df[feature].std(),
            "outlier_count": len(outliers),
            "outlier_percentage": len(outliers) / len(df) * 100
        })

        print(
            f"{feature}: {len(outliers)} outliers "
            f"({len(outliers) / len(df) * 100:.2f}%)"
        )

    # Save validation report
    report_df = pd.DataFrame(report)

    report_df.to_csv(
        REPORT_DIR / f"{dataset}_validation.csv",
        index=False
    )

    # Generate boxplot
    plt.figure(figsize=(12, 6))

    sample = df[FEATURE_COLUMNS].sample(
        n=min(10000, len(df)),
        random_state=42
    )

    sample.boxplot()

    plt.title(f"IMS Feature Outlier Analysis - {dataset}")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{dataset}_boxplot.png",
        dpi=300
    )

    plt.close()

    print("Validation completed for", dataset)


print("\nALL IMS FEATURE VALIDATION COMPLETED.")