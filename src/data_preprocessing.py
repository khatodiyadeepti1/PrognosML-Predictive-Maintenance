from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "C-MAPSS"

# Column names
columns = (
    ["unit_id", "cycle"]
    + [f"operational_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load FD001 training data
train_df = pd.read_csv(
    RAW_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Load FD001 testing data
test_df = pd.read_csv(
    RAW_DIR / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Load actual RUL values
rul_df = pd.read_csv(
    RAW_DIR / "RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)
print("RUL shape:", rul_df.shape)

print("\nTraining data:")
print(train_df.head())

# ==========================================
# STEP 2: MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

print("\nTraining missing values:")
print(train_df.isnull().sum())

print("\nTotal missing values in training:", train_df.isnull().sum().sum())

print("\nTesting missing values:")
print(test_df.isnull().sum())

print("\nTotal missing values in testing:", test_df.isnull().sum().sum())

print("\nRUL missing values:")
print(rul_df.isnull().sum())

print("\nTotal missing values in RUL:", rul_df.isnull().sum().sum())

# ==========================================
# STEP 3: DUPLICATE ANALYSIS
# ==========================================

print("\n========== DUPLICATE ANALYSIS ==========")

# Check completely duplicated rows
print("\nTraining duplicate rows:", train_df.duplicated().sum())
print("Testing duplicate rows:", test_df.duplicated().sum())

# Check duplicate engine-cycle combinations
print(
    "\nDuplicate engine-cycle records in training:",
    train_df.duplicated(subset=["unit_id", "cycle"]).sum()
)

print(
    "Duplicate engine-cycle records in testing:",
    test_df.duplicated(subset=["unit_id", "cycle"]).sum()
)

# ==========================================
# STEP 4: DATA TYPE ANALYSIS
# ==========================================

print("\n========== DATA TYPE ANALYSIS ==========")

print("\nTraining data types:")
print(train_df.dtypes)

print("\nTesting data types:")
print(test_df.dtypes)

print("\nRUL data types:")
print(rul_df.dtypes)

print(
    "\nNon-numeric columns:",
    train_df.select_dtypes(exclude="number").columns.tolist()
)

# ==========================================
# STEP 5: INFINITE VALUE ANALYSIS
# ==========================================

print("\n========== INFINITE VALUE ANALYSIS ==========")

print(
    "Training infinite values:",
    np.isinf(train_df.select_dtypes(include=np.number)).sum().sum()
)

print(
    "Testing infinite values:",
    np.isinf(test_df.select_dtypes(include=np.number)).sum().sum()
)

print(
    "RUL infinite values:",
    np.isinf(rul_df.select_dtypes(include=np.number)).sum().sum()
)

# ==========================================
# STEP 6: CONSTANT SENSOR ANALYSIS
# ==========================================

print("\n========== CONSTANT SENSOR ANALYSIS ==========")

sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

# Count unique values in each sensor
sensor_unique_values = train_df[sensor_columns].nunique()

print("\nUnique values in each sensor:")
print(sensor_unique_values)

#Identify constant sensors
constant_sensors = sensor_unique_values[
    sensor_unique_values == 1
].index.tolist()

print("\nConstant sensors:", constant_sensors)
print("Total constant sensors:", len(constant_sensors))

# ==========================================
# STEP 7: SENSOR STANDARD DEVIATION
# ==========================================

print("\n========== SENSOR STANDARD DEVIATION ==========")

sensor_std = train_df[sensor_columns].std()

print(sensor_std.sort_values())

# Visualize sensor standard deviations
plt.figure(figsize=(12, 6))

sensor_std.sort_values().plot(kind="bar")

plt.title("Standard Deviation of C-MAPSS FD001 Sensors")
plt.xlabel("Sensors")
plt.ylabel("Standard Deviation")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================================
# STEP 8: SENSOR DISTRIBUTION USING BOXPLOTS
# ==========================================

plt.figure(figsize=(16, 8))

train_df[sensor_columns].boxplot()

plt.title("Sensor Distribution and Outlier Analysis - FD001")
plt.xlabel("Sensors")
plt.ylabel("Sensor Readings")
plt.xticks(rotation=45)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# ==========================================
# STEP 9: IQR OUTLIER DETECTION
# ==========================================

print("\n========== IQR OUTLIER ANALYSIS ==========")

outlier_counts = {}

for sensor in sensor_columns:

    Q1 = train_df[sensor].quantile(0.25)
    Q3 = train_df[sensor].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = train_df[
        (train_df[sensor] < lower_bound) |
        (train_df[sensor] > upper_bound)
    ]

    outlier_counts[sensor] = len(outliers)

outlier_summary = pd.Series(outlier_counts)

print("\nOutliers in each sensor:")
print(outlier_summary)

print("\nTotal potential outliers:", outlier_summary.sum())

# ==========================================
# STEP 9: IQR OUTLIER ANALYSIS
# ==========================================

outlier_results = []

for sensor in sensor_columns:

    Q1 = train_df[sensor].quantile(0.25)
    Q3 = train_df[sensor].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = train_df[
        (train_df[sensor] < lower_limit) |
        (train_df[sensor] > upper_limit)
    ]

    outlier_results.append({
        "Sensor": sensor,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outlier Count": len(outliers),
        "Outlier Percentage": round(
            len(outliers) / len(train_df) * 100, 2
        )
    })

outlier_df = pd.DataFrame(outlier_results)

print("\n========== IQR OUTLIER ANALYSIS ==========")

print(outlier_df.to_string(index=False))

print("\nSensors Ranked by Outlier Count:")

print(
    outlier_df[outlier_df["Outlier Count"] > 0]
    .sort_values(
        by="Outlier Count",
        ascending=False
    )
    .to_string(index=False)
)

# ==========================================
# STEP 10: ENGINE AND CYCLE ANALYSIS
# ==========================================

print("\n========== ENGINE AND CYCLE ANALYSIS ==========")

# Number of unique engines
total_engines = train_df["unit_id"].nunique()

print("Total number of engines:", total_engines)

# Maximum cycle for each engine
engine_cycles = train_df.groupby("unit_id")["cycle"].max()

print("\nEngine cycle statistics:")
print(engine_cycles.describe())

# Visualize engine life cycles
plt.figure(figsize=(14, 6))

plt.bar(engine_cycles.index, engine_cycles.values)

plt.title("Operating Cycles of Individual Engines - FD001")
plt.xlabel("Engine ID")
plt.ylabel("Total Operating Cycles")

plt.tight_layout()
plt.show()

# ==========================================
# STEP 11: DESCRIPTIVE STATISTICS
# ==========================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

sensor_statistics = train_df[sensor_columns].describe().T

print(sensor_statistics)

# ==========================================
# STEP 12: SENSOR-CYCLE CORRELATION
# ==========================================

print("\n========== SENSOR-CYCLE CORRELATION ==========")

sensor_correlation = train_df[
    sensor_columns + ["cycle"]
].corr()["cycle"].drop("cycle")

print("\nCorrelation of sensors with operating cycles:")
print(sensor_correlation.sort_values())

# Correlation visualization
plt.figure(figsize=(12, 6))

sensor_correlation.sort_values().plot(kind="bar")

plt.title("Sensor Correlation with Operating Cycles - FD001")
plt.xlabel("Sensors")
plt.ylabel("Correlation")
plt.axhline(0, linestyle="--")

plt.tight_layout()
plt.show()

# ==========================================
# STEP 13: SENSOR TRENDS ACROSS ALL ENGINES
# ==========================================

print("\n========== SENSOR TRENDS ACROSS ALL ENGINES ==========")

selected_sensors = ["sensor_11", "sensor_4", "sensor_12"]

fig, axes = plt.subplots(3, 1, figsize=(14, 15))

for i, sensor in enumerate(selected_sensors):

    for engine_id, engine_data in train_df.groupby("unit_id"):
        axes[i].plot(
            engine_data["cycle"],
            engine_data[sensor],
            alpha=0.15,
            linewidth=0.8
        )

    axes[i].set_title(f"{sensor} Trends Across All 100 Engines")
    axes[i].set_xlabel("Operating Cycle")
    axes[i].set_ylabel("Sensor Reading")
    axes[i].grid(True)

plt.tight_layout()
plt.show()

# ==========================================================
# STEP 14: COMPLETE EDA FOR FD002, FD003 AND FD004
# ==========================================================

cmapss_data = {}

for fd in ["FD002", "FD003", "FD004"]:

    print("\n\n")
    print("=" * 65)
    print(f"          EXPLORATORY DATA ANALYSIS: {fd}")
    print("=" * 65)

    # ------------------------------------------------------
    # STEP 14.1: LOAD DATASET
    # ------------------------------------------------------

    train = pd.read_csv(
        RAW_DIR / f"train_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    test = pd.read_csv(
        RAW_DIR / f"test_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    rul = pd.read_csv(
        RAW_DIR / f"RUL_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    cmapss_data[fd] = {
        "train": train,
        "test": test,
        "rul": rul
    }

    print("\n========== DATASET SHAPES ==========")
    print("Training:", train.shape)
    print("Testing:", test.shape)
    print("RUL:", rul.shape)

    sensor_cols = [
        f"sensor_{i}" for i in range(1, 22)
    ]

    numeric_cols = train.select_dtypes(
        include=np.number
    ).columns

    # ------------------------------------------------------
    # STEP 14.2: MISSING VALUE ANALYSIS
    # ------------------------------------------------------

    print("\n========== MISSING VALUES ==========")

    print("Training missing values:")
    print(train.isnull().sum().sum())

    print("Testing missing values:")
    print(test.isnull().sum().sum())

    print("RUL missing values:")
    print(rul.isnull().sum().sum())

    # ------------------------------------------------------
    # STEP 14.3: DUPLICATE ANALYSIS
    # ------------------------------------------------------

    print("\n========== DUPLICATE ANALYSIS ==========")

    print("Training duplicate rows:", train.duplicated().sum())
    print("Testing duplicate rows:", test.duplicated().sum())

    print(
        "Training duplicate engine-cycle records:",
        train.duplicated(
            subset=["unit_id", "cycle"]
        ).sum()
    )

    print(
        "Testing duplicate engine-cycle records:",
        test.duplicated(
            subset=["unit_id", "cycle"]
        ).sum()
    )

    # ------------------------------------------------------
    # STEP 14.4: DATA TYPE ANALYSIS
    # ------------------------------------------------------

    print("\n========== DATA TYPES ==========")
    print(train.dtypes)

    print("\nNon-numeric columns:")
    print(
        train.select_dtypes(
            exclude=np.number
        ).columns.tolist()
    )

    # ------------------------------------------------------
    # STEP 14.5: INFINITE VALUE ANALYSIS
    # ------------------------------------------------------

    print("\n========== INFINITE VALUES ==========")

    print(
        "Training infinite values:",
        np.isinf(train[numeric_cols]).sum().sum()
    )

    print(
        "Testing infinite values:",
        np.isinf(
            test.select_dtypes(include=np.number)
        ).sum().sum()
    )

    # ------------------------------------------------------
    # STEP 14.6: CONSTANT SENSOR ANALYSIS
    # ------------------------------------------------------

    print("\n========== CONSTANT SENSOR ANALYSIS ==========")

    unique_values = train[sensor_cols].nunique()

    constant_sensors = unique_values[
        unique_values <= 1
    ].index.tolist()

    print("Constant sensors:", constant_sensors)
    print("Total constant sensors:", len(constant_sensors))

    # ------------------------------------------------------
    # STEP 14.7: SENSOR STANDARD DEVIATION
    # ------------------------------------------------------

    print("\n========== SENSOR STANDARD DEVIATION ==========")

    sensor_std = train[sensor_cols].std()

    print(sensor_std.sort_values(ascending=False))

    plt.figure(figsize=(12, 6))
    sensor_std.plot(kind="bar")
    plt.title(f"Sensor Standard Deviation - {fd}")
    plt.xlabel("Sensors")
    plt.ylabel("Standard Deviation")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # STEP 14.8: SENSOR BOXPLOTS
    # ------------------------------------------------------

    print("\n========== SENSOR BOXPLOTS ==========")

    plt.figure(figsize=(15, 7))

    train[sensor_cols].boxplot(
        rot=45,
        grid=True
    )

    plt.title(f"Sensor Distribution and Outliers - {fd}")
    plt.xlabel("Sensors")
    plt.ylabel("Sensor Readings")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # STEP 14.9: IQR OUTLIER ANALYSIS
    # ------------------------------------------------------

    print("\n========== IQR OUTLIER ANALYSIS ==========")

    outlier_results = []

    for sensor in sensor_cols:

        Q1 = train[sensor].quantile(0.25)
        Q3 = train[sensor].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = (
            (train[sensor] < lower_limit) |
            (train[sensor] > upper_limit)
        ).sum()

        percentage = (
            outliers / len(train)
        ) * 100

        outlier_results.append({
            "Sensor": sensor,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower Limit": lower_limit,
            "Upper Limit": upper_limit,
            "Outliers": outliers,
            "Percentage": percentage
        })

    outlier_df = pd.DataFrame(outlier_results)

    print(
        outlier_df.sort_values(
            by="Outliers",
            ascending=False
        ).to_string(index=False)
    )

    print(
        "\nTotal outlier occurrences across sensors:",
        outlier_df["Outliers"].sum()
    )

    # ------------------------------------------------------
    # STEP 14.10: ENGINE AND CYCLE ANALYSIS
    # ------------------------------------------------------

    print("\n========== ENGINE AND CYCLE ANALYSIS ==========")

    engine_cycles = train.groupby(
        "unit_id"
    )["cycle"].max()

    print("Total engines:", train["unit_id"].nunique())
    print("Minimum cycles:", engine_cycles.min())
    print("Maximum cycles:", engine_cycles.max())
    print("Average cycles:", engine_cycles.mean())
    print("Median cycles:", engine_cycles.median())
    print("Standard deviation:", engine_cycles.std())

    plt.figure(figsize=(12, 6))

    engine_cycles.plot(kind="hist", bins=20)

    plt.title(f"Engine Life Cycle Distribution - {fd}")
    plt.xlabel("Operating Cycles")
    plt.ylabel("Number of Engines")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # STEP 14.11: DESCRIPTIVE STATISTICS
    # ------------------------------------------------------

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    print(
        train[sensor_cols].describe().round(3)
    )

    # ------------------------------------------------------
    # STEP 14.12: SENSOR-CYCLE CORRELATION
    # ------------------------------------------------------

    print("\n========== SENSOR-CYCLE CORRELATION ==========")

    sensor_correlation = train[
        sensor_cols + ["cycle"]
    ].corr()["cycle"].drop("cycle")

    print(
        sensor_correlation.sort_values().round(4)
    )

    plt.figure(figsize=(12, 6))

    sensor_correlation.sort_values().plot(
        kind="bar"
    )

    plt.title(
        f"Sensor Correlation with Operating Cycles - {fd}"
    )

    plt.xlabel("Sensors")
    plt.ylabel("Correlation")
    plt.axhline(0, linestyle="--")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # STEP 14.13: SENSOR TRENDS ACROSS ALL ENGINES
    # ------------------------------------------------------

    print("\n========== SENSOR TRENDS ACROSS ALL ENGINES ==========")

    # Select three sensors with the strongest
    # absolute correlation with operating cycles.

    selected_sensors = (
        sensor_correlation.dropna()
        .abs()
        .sort_values(ascending=False)
        .head(3)
        .index.tolist()
    )

    print("Selected sensors for trend analysis:")
    print(selected_sensors)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 15)
    )

    for i, sensor in enumerate(selected_sensors):

        for engine_id, engine_data in train.groupby("unit_id"):

            axes[i].plot(
                engine_data["cycle"],
                engine_data[sensor],
                alpha=0.15,
                linewidth=0.8
            )

        axes[i].set_title(
            f"{sensor} Trends Across All Engines - {fd}"
        )

        axes[i].set_xlabel("Operating Cycle")
        axes[i].set_ylabel("Sensor Reading")
        axes[i].grid(True)

    plt.tight_layout()
    plt.show()

    print(f"\n========== {fd} EDA COMPLETED ==========")


print("\n\nALL REMAINING C-MAPSS DATASETS ANALYSED SUCCESSFULLY.")

# ==========================================
# STEP 1: CLEAN ALL C-MAPSS DATASETS
# ==========================================

print("\n========== C-MAPSS DATA CLEANING ==========")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "C-MAPSS"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

for fd in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\n========== CLEANING {fd} ==========")

    # Load original raw datasets
    train = pd.read_csv(
        RAW_DIR / f"train_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    test = pd.read_csv(
        RAW_DIR / f"test_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    rul = pd.read_csv(
        RAW_DIR / f"RUL_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    # 1. Remove exact duplicate rows
    train = train.drop_duplicates().copy()
    test = test.drop_duplicates().copy()

    # 2. Replace infinite values with NaN
    train = train.replace([np.inf, -np.inf], np.nan)
    test = test.replace([np.inf, -np.inf], np.nan)
    rul = rul.replace([np.inf, -np.inf], np.nan)

    # 3. Check missing values
    print("\nMissing values before handling:")
    print("Training:", train.isnull().sum().sum())
    print("Testing:", test.isnull().sum().sum())
    print("RUL:", rul.isnull().sum().sum())

    # 4. Identify constant sensors using training data only
    current_sensor_columns = [
        f"sensor_{i}" for i in range(1, 22)
    ]

    constant_sensors = [
        sensor for sensor in current_sensor_columns
        if train[sensor].nunique() <= 1
    ]

    print("\nConstant sensors:", constant_sensors)

    # 5. Remove constant sensors from train and test
    train = train.drop(columns=constant_sensors)
    test = test.drop(columns=constant_sensors)

    # 6. Save cleaned datasets
    train.to_csv(
        PROCESSED_DIR / f"train_{fd}.csv",
        index=False
    )

    test.to_csv(
        PROCESSED_DIR / f"test_{fd}.csv",
        index=False
    )

    rul.to_csv(
        PROCESSED_DIR / f"RUL_{fd}.csv",
        index=False
    )

    print("\nCleaning completed for", fd)
    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)
    print("RUL shape:", rul.shape)

    print("\nRemaining missing values:")
    print("Training:", train.isnull().sum().sum())
    print("Testing:", test.isnull().sum().sum())
    print("RUL:", rul.isnull().sum().sum())


print("\n========== ALL C-MAPSS DATASETS CLEANED ==========")

#==========================================
#IMS BEARING: COMPLETE DATASET INSPECTION
#========================================

IMS_DIR = PROJECT_ROOT / "data" / "raw" / "IMS_Bearing"

print("\n========== IMS BEARING DATASET ANALYSIS ==========")

ims_folders = ["1st_test", "2nd_test", "3rd_test"]

for folder in ims_folders:

    folder_path = IMS_DIR / folder

    print(f"\n{'=' * 50}")
    print(f"ANALYSING: {folder}")
    print(f"{'=' * 50}")

    if not folder_path.exists():
        print("Folder not found!")
        continue

    files = [f for f in folder_path.rglob("*") if f.is_file()]

    print("Total files:", len(files))

    # File extension analysis
    extension_counts = {}

    for file in files:
        extension = file.suffix if file.suffix else "No extension"
        extension_counts[extension] = extension_counts.get(extension, 0) + 1

    print("\nFile extensions:")
    for extension, count in extension_counts.items():
        print(f"{extension}: {count}")

    # Total folder size
    total_size = sum(file.stat().st_size for file in files)

    print(f"\nTotal size: {total_size / (1024 ** 2):.2f} MB")

    # Individual file size statistics
    if files:
        sizes = [file.stat().st_size for file in files]

        print(f"Smallest file: {min(sizes) / 1024:.2f} KB")
        print(f"Largest file: {max(sizes) / 1024:.2f} KB")

    # Sample filenames
    print("\nFirst 5 files:")

    for file in files[:5]:
        print(file.name)

print("\n========== IMS DATASET INSPECTION COMPLETED ==========")

# ==========================================
# IMS: RAW VIBRATION DATA INSPECTION
# ==========================================

print("\n========== IMS RAW DATA INSPECTION ==========")

for folder in ["1st_test", "2nd_test", "3rd_test"]:

    folder_path = IMS_DIR / folder
    files = sorted([f for f in folder_path.iterdir() if f.is_file()])

    print(f"\n========== {folder} ==========")

    if not files:
        print("No files found.")
        continue

    sample_file = files[0]

    print("Sample filename:", sample_file.name)

    with open(sample_file, "r", errors="replace") as file:
        lines = [file.readline() for _ in range(5)]

    print("\nFirst 5 rows:")

    for line in lines:
        print(line.rstrip())

    # Inspect number of columns
    first_row = lines[0].strip().split()

    print("\nColumns in each row:", len(first_row))
    print("Values in first row:", first_row)

print("\n========== IMS RAW INSPECTION COMPLETED ==========")

# ==========================================
# IMS: RAW VIBRATION DATA INSPECTION
# ==========================================

print("\n========== IMS RAW DATA INSPECTION 2 ==========")

for folder in ["1st_test", "2nd_test", "3rd_test"]:

    folder_path = IMS_DIR / folder

    # Search inside all nested subfolders
    files = sorted([
        f for f in folder_path.rglob("*")
        if f.is_file()
    ])

    print(f"\n========== {folder} ==========")

    if not files:
        print("No files found.")
        continue

    sample_file = files[0]

    print("Total recordings:", len(files))
    print("Sample file:", sample_file.name)
    print("Sample file path:", sample_file.relative_to(folder_path))

    with open(sample_file, "r", errors="replace") as file:
        lines = [file.readline() for _ in range(5)]

    print("\nFirst 5 rows:")

    for line in lines:
        print(line.rstrip())

    first_row = lines[0].strip().split()

    print("\nColumns in each row:", len(first_row))
    print("Values in first row:", first_row)

print("\n========== IMS RAW INSPECTION COMPLETED ==========")

# ==========================================
# IMS: DATA QUALITY ANALYSIS
# ==========================================

print("\n========== IMS DATA QUALITY ANALYSIS ==========")

for folder in ["1st_test", "2nd_test", "3rd_test"]:

    folder_path = IMS_DIR / folder

    files = [
        f for f in folder_path.rglob("*")
        if f.is_file()
    ]

    print(f"\n========== {folder} ==========")

    total_rows = 0
    empty_rows = 0
    invalid_rows = 0
    non_numeric_values = 0
    column_counts = {}
    row_counts = []

    for file_index, file_path in enumerate(files, start=1):

        file_rows = 0

        with open(file_path, "r", errors="replace") as file:

            for line in file:

                if not line.strip():
                    empty_rows += 1
                    continue

                values = line.split()
                file_rows += 1
                total_rows += 1

                column_count = len(values)

                column_counts[column_count] = (
                    column_counts.get(column_count, 0) + 1
                )

                try:
                    numeric_values = [float(value) for value in values]

                    if not np.all(np.isfinite(numeric_values)):
                        invalid_rows += 1

                except ValueError:
                    non_numeric_values += 1
                    invalid_rows += 1
                if file_index % 100 == 0:
                 print(
                    f"Processed {file_index}/{len(files)} recordings",
                    flush=True
                )
        row_counts.append(file_rows)


    print("Total recordings:", len(files))
    print("Total data rows:", total_rows)
    print("Empty rows:", empty_rows)
    print("Invalid rows:", invalid_rows)
    print("Non-numeric rows:", non_numeric_values)

    print("\nColumn count distribution:")
    print(column_counts)

    if row_counts:
        print("\nRecording length statistics:")
        print("Minimum rows:", min(row_counts))
        print("Maximum rows:", max(row_counts))
        print("Average rows:", round(np.mean(row_counts), 2))

print("\n========== IMS QUALITY ANALYSIS COMPLETED ==========")

from scipy.io import loadmat

CWRU_DIR = PROJECT_ROOT / "data" / "raw" / "CWRU"

print("\n========== CWRU DATASET INSPECTION ==========")

mat_files = list(CWRU_DIR.rglob("*.mat"))

print("Total MAT files:", len(mat_files))

if mat_files:
    sample_file = mat_files[0]
    print("\nSample file:", sample_file.name)

    data = loadmat(sample_file)

    print("\nAvailable keys:")
    print([key for key in data.keys() if not key.startswith("__")])

    for key, value in data.items():
        if not key.startswith("__"):
            print(key, "Shape:", value.shape)
else:
    print("No .mat files found. Check the CWRU folder.")

