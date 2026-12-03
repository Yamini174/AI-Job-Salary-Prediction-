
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

PRODUCTION_LOG_FILE = (
    PROJECT_DIR / "production_prediction_logs.csv"
)

OUTPUT_FILE = (
    DATA_DIR / "normalized_drift_diagnostic_report.html"
)

MAX_PRODUCTION_RECORDS = 100

DRIFT_THRESHOLD = 0.5


# --------------------------------------------------
# 2. CHECK PRODUCTION LOG
# --------------------------------------------------

if not PRODUCTION_LOG_FILE.exists():
    print("\nNORMALIZED DRIFT DIAGNOSTIC NOT GENERATED.")
    print("Production prediction log does not exist.")
    raise SystemExit(0)

try:
    production_logs = pd.read_csv(PRODUCTION_LOG_FILE)

except Exception as error:
    print("\nCOULD NOT READ PRODUCTION PREDICTION LOG.")
    print("Error:", error)
    raise SystemExit(1)

if production_logs.empty:
    print("\nNORMALIZED DRIFT DIAGNOSTIC NOT GENERATED.")
    print("Production prediction log contains no records.")
    raise SystemExit(0)

# Select the latest production-labelled records.
production = production_logs.tail(
    MAX_PRODUCTION_RECORDS
).copy()


# --------------------------------------------------
# 3. CHECK AND LOAD REFERENCE DATA
# --------------------------------------------------

if not REFERENCE_FILE.exists():
    print("\nNORMALIZED DRIFT DIAGNOSTIC NOT GENERATED.")
    print("Reference data file does not exist.")
    raise SystemExit(0)

try:
    reference = pd.read_csv(REFERENCE_FILE)

except Exception as error:
    print("\nCOULD NOT READ REFERENCE DATA.")
    print("Error:", error)
    raise SystemExit(1)

if reference.empty:
    print("\nNORMALIZED DRIFT DIAGNOSTIC NOT GENERATED.")
    print("Reference dataset contains no records.")
    raise SystemExit(0)


# --------------------------------------------------
# 4. DEFINE MONITORED FEATURES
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

feature_columns = (
    categorical_columns + numerical_columns
)


# --------------------------------------------------
# 5. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

missing_reference = [
    column
    for column in feature_columns
    if column not in reference.columns
]

missing_production = [
    column
    for column in feature_columns
    if column not in production.columns
]

if missing_reference or missing_production:
    raise ValueError(
        f"Missing reference columns: {missing_reference}\n"
        f"Missing production columns: {missing_production}"
    )

reference = reference[feature_columns].copy()

production = production[feature_columns].copy()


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

production["experience_level"] = (
    production["experience_level"].replace(
        experience_mapping
    )
)

production["employment_type"] = (
    production["employment_type"].replace(
        employment_mapping
    )
)


# --------------------------------------------------
# 7. PREPARE CATEGORICAL FEATURES
# --------------------------------------------------

for column in categorical_columns:

    reference[column] = (
        reference[column]
        .fillna("Missing")
        .astype(str)
    )

    production[column] = (
        production[column]
        .fillna("Missing")
        .astype(str)
    )


# --------------------------------------------------
# 8. PREPARE NUMERICAL FEATURES
# --------------------------------------------------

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
# 9. VALIDATE MISSING AND INVALID VALUES
# --------------------------------------------------

if reference.isnull().any().any():
    invalid_columns = reference.columns[
        reference.isnull().any()
    ].tolist()

    raise ValueError(
        "Reference data contains missing or invalid values "
        f"in: {invalid_columns}"
    )

if production.isnull().any().any():
    invalid_columns = production.columns[
        production.isnull().any()
    ].tolist()

    raise ValueError(
        "Production data contains missing or invalid values "
        f"in: {invalid_columns}"
    )


# --------------------------------------------------
# 10. CHECK INFINITE NUMERICAL VALUES
# --------------------------------------------------

if not np.isfinite(
    reference[numerical_columns].to_numpy(dtype=float)
).all():

    raise ValueError(
        "Reference data contains infinite numerical values."
    )

if not np.isfinite(
    production[numerical_columns].to_numpy(dtype=float)
).all():

    raise ValueError(
        "Production data contains infinite numerical values."
    )


# --------------------------------------------------
# 11. DISPLAY NORMALIZED CATEGORY COUNTS
# --------------------------------------------------

print("\nNORMALIZED PRODUCTION EXPERIENCE LEVELS:")

print(
    production["experience_level"]
    .value_counts()
    .to_string()
)

print("\nNORMALIZED PRODUCTION EMPLOYMENT TYPES:")

print(
    production["employment_type"]
    .value_counts()
    .to_string()
)


# --------------------------------------------------
# 12. GENERATE NORMALIZED DRIFT REPORT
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
# 13. SAVE DIAGNOSTIC REPORT
# --------------------------------------------------

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

result.save_html(
    str(OUTPUT_FILE)
)


# --------------------------------------------------
# 14. DISPLAY REPORT DETAILS
# --------------------------------------------------

print("\nNORMALIZED PRODUCTION DRIFT DIAGNOSTIC COMPLETED!")

print("Reference records:", len(reference))

print("Production-labelled records:", len(production))

print("Features monitored:", len(feature_columns))

print("Categorical features:", len(categorical_columns))

print("Numerical features:", len(numerical_columns))

print("Drift threshold:", DRIFT_THRESHOLD)

print("Report saved to:", OUTPUT_FILE)

print(
    "\nNote: Interpret drift results carefully because "
    "the production sample may be small."
)
