from pathlib import Path
import numpy as np
import pandas as pd
import re

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = PROCESSED_DIR / "feature_engineered"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Failure-risk thresholds (cycles)
HIGH_RISK = 15
MEDIUM_RISK = 30

# Rolling windows
ROLLING_WINDOWS = [5, 10, 20]


# ============================================================
# 2. C-MAPSS FEATURE ENGINEERING
# ============================================================

def engineer_cmapss():

    print("\nC-MAPSS FEATURE ENGINEERING STARTED")

    input_dir = PROCESSED_DIR / "C-MAPSS"
    output_dir = OUTPUT_DIR / "C-MAPSS"

    output_dir.mkdir(parents=True, exist_ok=True)

    for subset in ["FD001", "FD002", "FD003", "FD004"]:

        train_path = input_dir / f"train_{subset}.csv"
        test_path = input_dir / f"test_{subset}.csv"
        rul_path = input_dir / f"RUL_{subset}.csv"

        if not all(p.exists() for p in [train_path, test_path, rul_path]):
            print(f"Skipping {subset}: required files missing.")
            continue

        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        rul_values = pd.read_csv(rul_path)["RUL"].to_numpy()

        sensor_columns = [
            col for col in train.columns
            if col.startswith("sensor_")
        ]

        # ----------------------------------------------------
        # Training RUL target
        # ----------------------------------------------------

        train = train.sort_values(
            ["unit_id", "cycle"]
        ).reset_index(drop=True)

        max_cycles = train.groupby("unit_id")["cycle"].transform("max")

        train["RUL"] = max_cycles - train["cycle"]

        # ----------------------------------------------------
        # Test RUL target
        # ----------------------------------------------------

        test = test.sort_values(
            ["unit_id", "cycle"]
        ).reset_index(drop=True)

        test_units = sorted(test["unit_id"].unique())

        if len(test_units) != len(rul_values):
            raise ValueError(
                f"{subset}: Test units and RUL values do not match."
            )

        final_rul = dict(zip(test_units, rul_values))

        test_max_cycles = test.groupby("unit_id")["cycle"].max()

        test["RUL"] = (
            test["unit_id"].map(final_rul)
            + test["unit_id"].map(test_max_cycles)
            - test["cycle"]
        )

        # ----------------------------------------------------
        # Sensor feature engineering
        # ----------------------------------------------------

        def add_sensor_features(df):

            df = df.copy()

            grouped = df.groupby("unit_id", sort=False)

            for sensor in sensor_columns:

                # Previous cycle value
                df[f"{sensor}_lag1"] = grouped[sensor].shift(1)

                # Change from previous cycle
                df[f"{sensor}_change"] = (
                    df[sensor] - df[f"{sensor}_lag1"]
                )

                for window in ROLLING_WINDOWS:

                    rolling_mean = grouped[sensor].transform(
                        lambda x: x.rolling(
                            window, min_periods=1
                        ).mean()
                    )

                    rolling_std = grouped[sensor].transform(
                        lambda x: x.rolling(
                            window, min_periods=2
                        ).std()
                    )

                    df[f"{sensor}_rolling_mean_{window}"] = rolling_mean

                    df[f"{sensor}_rolling_std_{window}"] = rolling_std

            return df

        train = add_sensor_features(train)
        test = add_sensor_features(test)

        # ----------------------------------------------------
        # Failure-risk labels
        # ----------------------------------------------------

        def assign_risk(rul):

            if rul <= HIGH_RISK:
                return "High"

            elif rul <= MEDIUM_RISK:
                return "Medium"

            return "Low"

        train["risk_category"] = train["RUL"].apply(assign_risk)
        test["risk_category"] = test["RUL"].apply(assign_risk)

        # Numerical risk encoding
        risk_mapping = {
            "Low": 0,
            "Medium": 1,
            "High": 2
        }

        train["risk_encoded"] = train["risk_category"].map(risk_mapping)
        test["risk_encoded"] = test["risk_category"].map(risk_mapping)

        # ----------------------------------------------------
        # Save outputs
        # ----------------------------------------------------

        train.to_csv(
            output_dir / f"train_{subset}_engineered.csv",
            index=False
        )

        test.to_csv(
            output_dir / f"test_{subset}_engineered.csv",
            index=False
        )

        print(
            f"{subset} completed | "
            f"Train: {train.shape} | Test: {test.shape}"
        )

    print("C-MAPSS FEATURE ENGINEERING COMPLETED")


# ============================================================
# 3. IMS BEARING FEATURE ENGINEERING
# ============================================================

def engineer_ims():

    print("\nIMS BEARING FEATURE ENGINEERING STARTED")

    input_dir = PROCESSED_DIR / "IMS_Bearing"
    output_dir = OUTPUT_DIR / "IMS_Bearing"

    output_dir.mkdir(parents=True, exist_ok=True)

    files = [
        "1st_test_features_cleaned.csv",
        "2nd_test_features_cleaned.csv",
        "3rd_test_features_cleaned.csv"
    ]

    vibration_features = [
        "mean",
        "std",
        "variance",
        "rms",
        "peak_to_peak",
        "crest_factor",
        "skewness",
        "kurtosis"
    ]

    for filename in files:

        input_path = input_dir / filename

        if not input_path.exists():
            print(f"Skipping {filename}: file not found.")
            continue

        df = pd.read_csv(input_path)
        print("Duplicate columns:", df.columns[df.columns.duplicated()].tolist())
        print("Vibration features:", vibration_features)
        print("Number of vibration features:", len(vibration_features))

              # Sort recordings chronologically
        df = df.sort_values(
            ["dataset", "recording", "channel", "window"]
        ).reset_index(drop=True)

        group_columns = ["dataset", "recording", "channel"]

        grouped = df.groupby(
            group_columns, sort=False
        )[vibration_features]

        engineered_features = []

      # Lag features
    lag = grouped.shift(1)

      # Calculate change BEFORE renaming lag columns
    change = df[vibration_features] - lag

     # Rename columns
    lag.columns = [f"{col}_lag1" for col in vibration_features]
    change.columns = [f"{col}_change" for col in vibration_features]

    engineered_features.append(lag)
    engineered_features.append(change)
        # Rolling features
    for window in ROLLING_WINDOWS:

            rolling_mean = grouped.rolling(
                window, min_periods=1
            ).mean().reset_index(level=group_columns, drop=True)

            rolling_mean.columns = [
                f"{col}_rolling_mean_{window}"
                for col in vibration_features
            ]
            engineered_features.append(rolling_mean)

            rolling_std = grouped.rolling(
                window, min_periods=2
            ).std().reset_index(level=group_columns, drop=True)

            rolling_std.columns = [
                f"{col}_rolling_std_{window}"
                for col in vibration_features
            ]
            engineered_features.append(rolling_std)

        # Add all engineered columns together
    df = pd.concat(
            [df] + engineered_features,
            axis=1
        )

        # Save engineered data
    output_name = filename.replace(
            "_cleaned.csv", "_engineered.csv"
        )

    df.to_csv(
            output_dir / output_name,
            index=False
        )

    print(f"{filename} completed | Shape: {df.shape}")

    print("IMS BEARING FEATURE ENGINEERING COMPLETED")


# ============================================================
# 4. CWRU FEATURE ENGINEERING
# ============================================================

def engineer_cwru():

    print("\nCWRU FEATURE ENGINEERING STARTED")

    input_path = PROCESSED_DIR / "CWRU" / "CWRU_features.csv"

    output_dir = OUTPUT_DIR / "CWRU"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print("CWRU feature file not found.")
        return

    df = pd.read_csv(input_path)

    # --------------------------------------------------------
    # Fault label encoding
    # --------------------------------------------------------

    label_mapping = {
        "Normal": 0,
        "Inner_Race": 1,
        "Outer_Race": 2,
        "Ball": 3
    }

    df["fault_encoded"] = df["label"].map(label_mapping)

    # --------------------------------------------------------
    # Fault severity extraction
    # --------------------------------------------------------

    def extract_fault_size(filename):

        if pd.isna(filename):
            return np.nan

        match = re.search(
            r"(?:IR|OR|B)(\d{3})",
            str(filename).upper()
        )

        if match:
            return int(match.group(1)) / 1000

        return np.nan

    if "filename" in df.columns:

        df["fault_size"] = df["filename"].apply(
            extract_fault_size
        )

    # --------------------------------------------------------
    # Signal trend features
    # --------------------------------------------------------

    signal_features = [
        "rms",
        "std",
        "variance",
        "peak_to_peak",
        "crest_factor",
        "kurtosis",
        "spectral_energy",
        "spectral_entropy"
    ]

    if "filename" in df.columns and "channel" in df.columns:

        df = df.sort_values(
            ["filename", "channel", "window"]
        ).reset_index(drop=True)

        group = df.groupby(
            ["filename", "channel"],
            sort=False
        )

        for feature in signal_features:

            if feature not in df.columns:
                continue

            df[f"{feature}_change"] = (
                group[feature].diff()
            )

            df[f"{feature}_rolling_mean_5"] = (
                group[feature].transform(
                    lambda x: x.rolling(
                        5, min_periods=1
                    ).mean()
                )
            )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df.to_csv(
        output_dir / "CWRU_engineered.csv",
        index=False
    )

    print("CWRU FEATURE ENGINEERING COMPLETED")
    print("Final shape:", df.shape)

    print("\nFault distribution:")
    print(df["label"].value_counts(dropna=False))


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("PROGNOSML FEATURE ENGINEERING")
    print("=" * 60)

    engineer_cmapss()

    engineer_ims()

    engineer_cwru()

    print("\n" + "=" * 60)
    print("ALL FEATURE ENGINEERING COMPLETED")
    print("=" * 60)