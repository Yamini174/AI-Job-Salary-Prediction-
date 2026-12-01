
import pandas as pd
from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data_drift"

# Load datasets
reference_data = pd.read_csv(DATA_DIR / "reference_data.csv")
production_logs = pd.read_csv(PROJECT_DIR / "prediction_logs.csv")

# Use only the 18 model input features
feature_columns = reference_data.columns.tolist()

reference_data = reference_data[feature_columns].copy()
production_data = production_logs[feature_columns].copy()

# Match production column data types to reference data
for column in feature_columns:
    if pd.api.types.is_numeric_dtype(reference_data[column]):
        production_data[column] = pd.to_numeric(
            production_data[column], errors="coerce"
        )
    else:
        production_data[column] = production_data[column].astype(str)

# Validate data
if production_data.empty:
    raise ValueError("No production predictions found.")

if production_data.isnull().any().any():
    raise ValueError("Production data contains missing or invalid values.")

print("Reference data shape:", reference_data.shape)
print("Production data shape:", production_data.shape)
print("Features monitored:", len(feature_columns))

# Generate production drift report
report = Report([
    DataDriftPreset()
])

snapshot = report.run(
    current_data=production_data,
    reference_data=reference_data
)

# Save a separate production report
report_path = DATA_DIR / "production_data_drift_report.html"
snapshot.save_html(str(report_path))

print("\nProduction drift report generated successfully!")
print("Report location:", report_path)
