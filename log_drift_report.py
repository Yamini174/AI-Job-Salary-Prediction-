
import pandas as pd
import mlflow

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data_drift"

REFERENCE_FILE = DATA_DIR / "reference_data.csv"
PRODUCTION_LOG_FILE = PROJECT_DIR / "production_prediction_logs.csv"
REPORT_PATH = DATA_DIR / "production_data_drift_report.html"

# --------------------------------------------------
# 2. DEFINE THE 18 MONITORED FEATURES
# --------------------------------------------------

feature_columns = [
    "job_title",
    "salary_currency",
    "experience_level",
    "employment_type",
    "company_location",
    "company_size",
    "employee_residence",
    "education_required",
    "industry",
    "company_name",
    "remote_ratio",
    "years_experience",
    "job_description_length",
    "benefits_score",
    "posting_year",
    "posting_month",
    "days_to_deadline",
    "skills_count"
]

# --------------------------------------------------
# 3. CHECK PRODUCTION DATA
# --------------------------------------------------

if not PRODUCTION_LOG_FILE.exists():
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Production prediction log does not exist yet.")
    print("Create production-labelled predictions first.")
    raise SystemExit(0)

try:
    production_data = pd.read_csv(PRODUCTION_LOG_FILE)

except pd.errors.EmptyDataError:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Production prediction log is empty.")
    raise SystemExit(0)

except Exception as error:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Could not read production prediction log.")
    print("Error:", error)
    raise SystemExit(1)

if production_data.empty:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Production prediction log contains no records.")
    raise SystemExit(0)

# --------------------------------------------------
# 4. CHECK REFERENCE DATA
# --------------------------------------------------

if not REFERENCE_FILE.exists():
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Reference data file is missing.")
    raise SystemExit(0)

try:
    reference_data = pd.read_csv(REFERENCE_FILE)

except pd.errors.EmptyDataError:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Reference data file is empty.")
    raise SystemExit(0)

except Exception as error:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Could not read reference data.")
    print("Error:", error)
    raise SystemExit(1)

if reference_data.empty:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Reference data contains no records.")
    raise SystemExit(0)

# --------------------------------------------------
# 5. VALIDATE MONITORED FEATURES
# --------------------------------------------------

missing_reference = [
    column for column in feature_columns
    if column not in reference_data.columns
]

missing_production = [
    column for column in feature_columns
    if column not in production_data.columns
]

if missing_reference:
    raise ValueError(
        f"Reference data is missing monitored features: "
        f"{missing_reference}"
    )

if missing_production:
    raise ValueError(
        f"Production data is missing monitored features: "
        f"{missing_production}"
    )

# --------------------------------------------------
# 6. CHECK PRODUCTION REPORT
# --------------------------------------------------

if not REPORT_PATH.exists():
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Production drift report does not exist.")
    print("Run production_drift_report.py first.")
    raise SystemExit(0)

if REPORT_PATH.stat().st_mtime < PRODUCTION_LOG_FILE.stat().st_mtime:
    print("\nMLflow DRIFT LOGGING SKIPPED.")
    print("Production drift report is older than production data.")
    print("Regenerate the production drift report first.")
    raise SystemExit(0)

# --------------------------------------------------
# 7. LOG REPORT TO MLFLOW
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("AI_Job_Salary_Prediction_ML_Local")

with mlflow.start_run(
    run_name="Production_Data_Drift_Monitoring"
):

    mlflow.log_param("monitoring_tool", "Evidently AI")
    mlflow.log_param("evidently_version", "0.7.23")
    mlflow.log_param("reference_records", len(reference_data))
    mlflow.log_param("production_records", len(production_data))
    mlflow.log_param("total_features", len(feature_columns))
    mlflow.log_param("report_type", "Production Data Drift")

    mlflow.log_artifact(
        str(REPORT_PATH),
        artifact_path="data_drift"
    )

    print("\nProduction drift report logged successfully!")
    print("Reference records:", len(reference_data))
    print("Production-labelled records:", len(production_data))
    print("Features monitored:", len(feature_columns))
    print("Report:", REPORT_PATH)

print("\nMLflow production drift logging completed!")
