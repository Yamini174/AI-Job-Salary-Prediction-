
from pathlib import Path

import numpy as np
import pandas as pd

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data_drift"

REFERENCE_FILE = DATA_DIR / "reference_data.csv"
PRODUCTION_LOG_FILE = PROJECT_DIR / "production_prediction_logs.csv"

REPORT_FILE = DATA_DIR / "production_data_drift_report.html"

MIN_PRODUCTION_RECORDS = 30
MAX_PRODUCTION_RECORDS = 100
DRIFT_THRESHOLD = 0.5


# --------------------------------------------------
# 2. DEFINE MONITORED FEATURES
# --------------------------------------------------

categorical_columns = [
    "job_title",
    "salary_currency",
    "experience_level",
    "employment_type",
    "company_location",
    "company_size",
    "employee_residence",
    "education_required",
    "industry",
    "company_name"
]

numerical_columns = [
    "remote_ratio",
    "years_experience",
    "job_description_length",
    "benefits_score",
    "posting_year",
    "posting_month",
    "days_to_deadline",
    "skills_count"
]

feature_columns = categorical_columns + numerical_columns


# --------------------------------------------------
# 3. CHECK PRODUCTION LOG
# --------------------------------------------------

if not PRODUCTION_LOG_FILE.exists():
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Production prediction log does not exist.")
    print("Make production-labelled predictions first.")
    raise SystemExit(0)

try:
    production_logs = pd.read_csv(PRODUCTION_LOG_FILE)

except pd.errors.EmptyDataError:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Production prediction log is empty.")
    raise SystemExit(0)

except Exception as error:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Could not read production prediction log.")
    print("Error:", error)
    raise SystemExit(1)

if production_logs.empty:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Production prediction log contains no records.")
    raise SystemExit(0)

production_count = len(production_logs)

print("\nPRODUCTION-LABELLED RECORDS:", production_count)

if production_count < MIN_PRODUCTION_RECORDS:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print(
        f"At least {MIN_PRODUCTION_RECORDS} production-labelled "
        "production predictions are required."
    )
    print("Current production records:", production_count)
    raise SystemExit(0)

# Select the latest production-labelled predictions.
production_logs = production_logs.tail(
    MAX_PRODUCTION_RECORDS
).copy()


# --------------------------------------------------
# 4. CHECK AND LOAD REFERENCE DATA
# --------------------------------------------------

if not REFERENCE_FILE.exists():
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Reference data file is missing.")
    raise SystemExit(1)

try:
    reference_data = pd.read_csv(REFERENCE_FILE)

except pd.errors.EmptyDataError:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Reference data file is empty.")
    raise SystemExit(1)

except Exception as error:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Could not read reference data.")
    print("Error:", error)
    raise SystemExit(1)

if reference_data.empty:
    print("\nPRODUCTION DRIFT REPORT NOT GENERATED.")
    print("Reference data contains no records.")
    raise SystemExit(1)


# --------------------------------------------------
# 5. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

missing_reference = [
    column
    for column in feature_columns
    if column not in reference_data.columns
]

missing_production = [
    column
    for column in feature_columns
    if column not in production_logs.columns
]

if missing_reference or missing_production:
    raise ValueError(
        f"Missing reference columns: {missing_reference}\n"
        f"Missing production columns: {missing_production}"
    )

reference_data = reference_data[feature_columns].copy()

production_data = production_logs[feature_columns].copy()


# --------------------------------------------------
# 6. NORMALIZE CATEGORY LABELS
# --------------------------------------------------

experience_mapping = {
    "Entry-level": "EN",
    "Mid-level": "MI",
    "Senior": "SE",
    "Executive": "EX"
}

employment_mapping = {
    "Full-time": "FT",
    "Part-time": "PT",
    "Contract": "CT",
    "Freelance": "FL"
}

production_data["experience_level"] = (
    production_data["experience_level"]
    .replace(experience_mapping)
)

production_data["employment_type"] = (
    production_data["employment_type"]
    .replace(employment_mapping)
)


# --------------------------------------------------
# 7. PREPARE DATA TYPES
# --------------------------------------------------

for column in categorical_columns:

    reference_data[column] = (
        reference_data[column]
        .fillna("Missing")
        .astype(str)
        .str.strip()
    )

    production_data[column] = (
        production_data[column]
        .fillna("Missing")
        .astype(str)
        .str.strip()
    )

for column in numerical_columns:

    reference_data[column] = pd.to_numeric(
        reference_data[column],
        errors="coerce"
    )

    production_data[column] = pd.to_numeric(
        production_data[column],
        errors="coerce"
    )


# --------------------------------------------------
# 8. VALIDATE DATA QUALITY
# --------------------------------------------------

if reference_data[numerical_columns].isnull().any().any():
    invalid_columns = (
        reference_data[numerical_columns]
        .columns[
            reference_data[numerical_columns].isnull().any()
        ]
        .tolist()
    )

    raise ValueError(
        "Reference data contains missing or invalid numerical values. "
        f"Columns: {invalid_columns}"
    )

if production_data[numerical_columns].isnull().any().any():
    invalid_columns = (
        production_data[numerical_columns]
        .columns[
            production_data[numerical_columns].isnull().any()
        ]
        .tolist()
    )

    raise ValueError(
        "Production data contains missing or invalid numerical values. "
        f"Columns: {invalid_columns}"
    )

if np.isinf(
    reference_data[numerical_columns].to_numpy(dtype=float)
).any():
    raise ValueError(
        "Reference data contains infinite numerical values."
    )

if np.isinf(
    production_data[numerical_columns].to_numpy(dtype=float)
).any():
    raise ValueError(
        "Production data contains infinite numerical values."
    )

for column in categorical_columns:

    if reference_data[column].eq("").any():
        raise ValueError(
            f"Reference data contains empty values in {column}."
        )

    if production_data[column].eq("").any():
        raise ValueError(
            f"Production data contains empty values in {column}."
        )


# --------------------------------------------------
# 9. DISPLAY DATA DETAILS
# --------------------------------------------------

print("\nREFERENCE DATA SHAPE:", reference_data.shape)
print("PRODUCTION DATA SHAPE:", production_data.shape)

print("\nCATEGORICAL FEATURES:", len(categorical_columns))
print("NUMERICAL FEATURES:", len(numerical_columns))
print("TOTAL FEATURES:", len(feature_columns))

print("\nPRODUCTION EXPERIENCE LEVELS:")
print(
    production_data["experience_level"]
    .value_counts()
    .to_string()
)

print("\nPRODUCTION EMPLOYMENT TYPES:")
print(
    production_data["employment_type"]
    .value_counts()
    .to_string()
)


# --------------------------------------------------
# 10. PREPARE EVIDENTLY DATASETS
# --------------------------------------------------

data_definition = DataDefinition(
    categorical_columns=categorical_columns,
    numerical_columns=numerical_columns
)

reference_dataset = Dataset.from_pandas(
    reference_data,
    data_definition=data_definition
)

production_dataset = Dataset.from_pandas(
    production_data,
    data_definition=data_definition
)


# --------------------------------------------------
# 11. GENERATE PRODUCTION DRIFT REPORT
# --------------------------------------------------

print("\nGenerating production drift report...")

report = Report([
    DataDriftPreset(
        drift_share=DRIFT_THRESHOLD
    )
])

result = report.run(
    reference_data=reference_dataset,
    current_data=production_dataset
)


# --------------------------------------------------
# 12. SAVE REPORT
# --------------------------------------------------

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

result.save_html(str(REPORT_FILE))

print("\nPRODUCTION DRIFT REPORT GENERATED SUCCESSFULLY!")

print("Reference records:", len(reference_data))
print("Production records:", len(production_data))
print("Categorical features:", len(categorical_columns))
print("Numerical features:", len(numerical_columns))
print("Total features:", len(feature_columns))
print("Drift threshold:", DRIFT_THRESHOLD)
print("Report location:", REPORT_FILE)
