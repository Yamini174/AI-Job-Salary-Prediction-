
from pathlib import Path
from datetime import datetime
import json

# Project paths
BASE_DIR = Path(__file__).resolve().parent
REPORT_FILE = BASE_DIR / "data_drift" / "recent_predictions_drift_report.html"
ALERT_FILE = BASE_DIR / "data_drift" / "drift_alert_history.json"

def check_drift():

    print("\n========== DATA DRIFT ALERT SYSTEM ==========\n")

    # Check whether report exists
    if not REPORT_FILE.exists():
        print("ERROR: Drift report not found.")
        print("Generate the report first.")
        return

    # Read the latest report
    report_content = REPORT_FILE.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    # Check drift status from report
    if "Dataset Drift is detected" in report_content:
        drift_detected = True
    elif "No dataset drift detected" in report_content:
        drift_detected = False
    else:
        print("WARNING: Could not identify drift status.")
        print("Please inspect the HTML report.")
        return

    timestamp = datetime.now().isoformat(timespec="seconds")

    # Prepare alert
    if drift_detected:
        status = "DRIFT DETECTED"
        message = (
            "Data drift detected in recent production predictions. "
            "Model input distributions should be investigated."
        )
        print("ALERT: DATA DRIFT DETECTED!")
    else:
        status = "NO DRIFT"
        message = "No dataset drift detected."
        print("SUCCESS: No data drift detected.")

    print("Status:", status)
    print("Time:", timestamp)
    print("Message:", message)

    # Load existing alert history
    if ALERT_FILE.exists():
        with open(ALERT_FILE, "r", encoding="utf-8") as file:
            history = json.load(file)
    else:
        history = []

    # Add current alert
    history.append({
        "timestamp": timestamp,
        "status": status,
        "message": message
    })

    # Save alert history
    with open(ALERT_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nAlert history saved successfully.")
    print("============================================\n")


if __name__ == "__main__":
    check_drift()
