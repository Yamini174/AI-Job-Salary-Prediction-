
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

reference = pd.read_csv("data_drift/reference_data.csv")
production = pd.read_csv("prediction_logs.csv")

# Select the latest 100 production predictions
production = production.tail(100).copy()


# --------------------------------------------------
# 2. DEFINE FEATURE TYPES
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
# 3. SELECT THE 18 MODEL INPUT FEATURES
# --------------------------------------------------

reference = reference[feature_columns].copy()
production = production[feature_columns].copy()


# --------------------------------------------------
# 4. SET CORRECT DATA TYPES
# --------------------------------------------------

for column in categorical_columns:
    reference[column] = reference[column].astype(str)
    production[column] = production[column].astype(str)

for column in numerical_columns:
    reference[column] = pd.to_numeric(
        reference[column], errors="coerce"
    )

    production[column] = pd.to_numeric(
        production[column], errors="coerce"
    )


# --------------------------------------------------
# 5. DEFINE EVIDENTLY DATA TYPES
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
# 6. GENERATE DATA DRIFT REPORT
# --------------------------------------------------

report = Report([
    DataDriftPreset(drift_share=0.5)
])

result = report.run(
    reference_data=reference_dataset,
    current_data=production_dataset
)


# --------------------------------------------------
# 7. SAVE HTML REPORT
# --------------------------------------------------

result.save_html(
    "data_drift/recent_predictions_drift_report.html"
)


# --------------------------------------------------
# 8. DISPLAY REPORT DETAILS
# --------------------------------------------------

print("\nRECENT PREDICTIONS DRIFT REPORT GENERATED SUCCESSFULLY!")

print("Reference records:", len(reference))
print("Production records:", len(production))
print("Features monitored:", len(feature_columns))
print("Categorical features:", len(categorical_columns))
print("Numerical features:", len(numerical_columns))

print("\nCATEGORICAL FEATURES:")
print(categorical_columns)

print("\nNUMERICAL FEATURES:")
print(numerical_columns)

print("\nHTML REPORT SAVED:")
print("data_drift/recent_predictions_drift_report.html")
