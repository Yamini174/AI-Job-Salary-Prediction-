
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

REPORT_FILE = DATA_DIR / "recent_predictions_drift_report.html"

MIN_PRODUCTION_RECORDS = 30
MAX_PRODUCTION_RECORDS = 100


# --------------------------------------------------
# 2. CHECK PRODUCTION LOG
# --------------------------------------------------

if not PRODUCTION_LOG_FILE.exists():
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Production prediction log does not exist yet.")
    print("Make production-labelled predictions through the application.")
    raise SystemExit(0)

try:
    production_logs = pd.read_csv(PRODUCTION_LOG_FILE)

except pd.errors.EmptyDataError:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Production prediction log is empty.")
    raise SystemExit(0)

except Exception as error:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Could not read production prediction log.")
    print("Error:", error)
    raise SystemExit(1)

if production_logs.empty:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Production prediction log contains no records.")
    raise SystemExit(0)

# Select only the latest production-labelled predictions.
production_logs = production_logs.tail(
    MAX_PRODUCTION_RECORDS
).copy()


# --------------------------------------------------
# 3. CHECK MINIMUM PRODUCTION RECORDS
# --------------------------------------------------

if len(production_logs) < MIN_PRODUCTION_RECORDS:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print(
        f"At least {MIN_PRODUCTION_RECORDS} production-labelled "
        "production predictions are required."
    )
    print("Current production records:", len(production_logs))
    print("Continue collecting production-labelled predictions.")
    raise SystemExit(0)


# --------------------------------------------------
# 4. CHECK AND LOAD REFERENCE DATA
# --------------------------------------------------

if not REFERENCE_FILE.exists():
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Reference data file is missing.")
    print("Expected location:", REFERENCE_FILE)
    raise SystemExit(0)

try:
    reference = pd.read_csv(REFERENCE_FILE)

except pd.errors.EmptyDataError:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Reference data file is empty.")
    raise SystemExit(0)

except Exception as error:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Could not read reference data.")
    print("Error:", error)
    raise SystemExit(1)

if reference.empty:
    print("\nRECENT DRIFT REPORT NOT GENERATED.")
    print("Reference data contains no records.")
    raise SystemExit(0)


# --------------------------------------------------
# 5. DEFINE MONITORED FEATURES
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
# 6. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

missing_reference = [
    column
    for column in feature_columns
    if column not in reference.columns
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

reference = reference[feature_columns].copy()
production = production_logs[feature_columns].copy()


# --------------------------------------------------
# 7. NORMALIZE CATEGORY LABELS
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

production["experience_level"] = (
    production["experience_level"].replace(experience_mapping)
)

production["employment_type"] = (
    production["employment_type"].replace(employment_mapping)
)


# --------------------------------------------------
# 8. PREPARE DATA TYPES
# --------------------------------------------------

for column in categorical_columns:

    reference[column] = (
        reference[column]
        .fillna("Missing")
        .astype(str)
        .str.strip()
    )

    production[column] = (
        production[column]
        .fillna("Missing")
        .astype(str)
        .str.strip()
    )

for column in numerical_columns:

    reference[column] = pd.to_numeric(
        reference[column],
        errors="coerce"
    )

    production[column] = pd.to_numeric(
        production[column],
        errors="coerce"
    )


# --------------------------------------------------
# 9. VALIDATE DATA QUALITY
# --------------------------------------------------

# Check missing or invalid numerical values.

if reference[numerical_columns].isnull().any().any():
    invalid_columns = (
        reference[numerical_columns]
        .columns[
            reference[numerical_columns].isnull().any()
        ]
        .tolist()
    )

    raise ValueError(
        "Reference data contains missing or invalid numerical values. "
        f"Columns: {invalid_columns}"
    )

if production[numerical_columns].isnull().any().any():
    invalid_columns = (
        production[numerical_columns]
        .columns[
            production[numerical_columns].isnull().any()
        ]
        .tolist()
    )

    raise ValueError(
        "Production data contains missing or invalid numerical values. "
        f"Columns: {invalid_columns}"
    )


# Check infinite numerical values.

reference_numeric = reference[numerical_columns]
production_numeric = production[numerical_columns]

if np.isinf(reference_numeric.to_numpy(dtype=float)).any():
    raise ValueError(
        "Reference data contains infinite numerical values."
    )

if np.isinf(production_numeric.to_numpy(dtype=float)).any():
    raise ValueError(
        "Production data contains infinite numerical values."
    )


# Check empty categorical values.

for column in categorical_columns:

    if reference[column].eq("").any():
        raise ValueError(
            f"Reference data contains empty category values in {column}."
        )

    if production[column].eq("").any():
        raise ValueError(
            f"Production data contains empty category values in {column}."
        )


# --------------------------------------------------
# 10. DISPLAY DATA DETAILS
# --------------------------------------------------

print("\nREFERENCE RECORDS:", len(reference))

print(
    "RECENT PRODUCTION RECORDS:",
    len(production)
)

print(
    "FEATURES MONITORED:",
    len(feature_columns)
)

print("\nNORMALIZED EXPERIENCE LEVELS:")
print(
    production["experience_level"]
    .value_counts()
    .to_string()
)

print("\nNORMALIZED EMPLOYMENT TYPES:")
print(
    production["employment_type"]
    .value_counts()
    .to_string()
)


# --------------------------------------------------
# 11. PREPARE EVIDENTLY DATASETS
# --------------------------------------------------

data_definition = DataDefinition(
    categorical_columns=categorical_columns,
    numerical_columns=numerical_columns
)

reference_dataset = Dataset.from_pandas(
    reference,
    data_definition=data_definition
)

production_dataset = Dataset.from_pandas(
    production,
    data_definition=data_definition
)


# --------------------------------------------------
# 12. GENERATE DRIFT REPORT
# --------------------------------------------------

report = Report([
    DataDriftPreset(drift_share=0.5)
])

result = report.run(
    reference_data=reference_dataset,
    current_data=production_dataset
)


# --------------------------------------------------
# 13. SAVE REPORT
# --------------------------------------------------

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

result.save_html(str(REPORT_FILE))

print("\nRECENT PRODUCTION DRIFT REPORT GENERATED!")

print("Reference records:", len(reference))
print("Production records:", len(production))
print("Features monitored:", len(feature_columns))
print("Drift threshold: 0.5")
print("Report saved to:", REPORT_FILE)
