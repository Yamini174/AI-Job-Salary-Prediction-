
from pathlib import Path
from datetime import datetime
import json


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PRODUCTION_LOG_FILE = (
    BASE_DIR / "production_prediction_logs.csv"
)

REPORT_FILE = (
    BASE_DIR
    / "data_drift"
    / "recent_predictions_drift_report.html"
)

ALERT_FILE = (
    BASE_DIR
    / "data_drift"
    / "drift_alert_history.json"
)


# --------------------------------------------------
# 2. DRIFT ALERT SYSTEM
# --------------------------------------------------

def check_drift():

    print("\n========== DATA DRIFT ALERT SYSTEM ==========\n")

    # Check production prediction log
    if not PRODUCTION_LOG_FILE.exists():

        print("ALERT SYSTEM NOT RUN.")
        print("Production prediction log does not exist yet.")
        print("Make Production-labelled predictions first.")
        return

    # Check whether production log contains records
    if PRODUCTION_LOG_FILE.stat().st_size == 0:

        print("ALERT SYSTEM NOT RUN.")
        print("Production prediction log is empty.")
        return

    # Check whether drift report exists
    if not REPORT_FILE.exists():

        print("ALERT SYSTEM NOT RUN.")
        print("Recent production drift report not found.")
        print("Generate the drift report first.")
        return

    # Prevent using an outdated drift report
    if (
        REPORT_FILE.stat().st_mtime
        < PRODUCTION_LOG_FILE.stat().st_mtime
    ):

        print("ALERT SYSTEM NOT RUN.")
        print("Drift report is older than production prediction data.")
        print("Regenerate the drift report first.")
        return

    # Read the latest report
    try:

        report_content = REPORT_FILE.read_text(
            encoding="utf-8",
            errors="ignore"
        ).lower()

    except OSError as error:

        print("Could not read the drift report.")
        print("Error:", error)
        return

    # Identify drift status
    if "dataset drift is detected" in report_content:

        drift_detected = True

    elif "no dataset drift detected" in report_content:

        drift_detected = False

    else:

        print("WARNING: Could not identify drift status.")
        print("Please inspect the HTML report.")
        return

    timestamp = datetime.now().isoformat(
        timespec="seconds"
    )

    # Prepare alert
    if drift_detected:

        status = "DRIFT DETECTED"

        message = (
            "Data drift detected in recent production-labelled "
            "predictions. Model input distributions should be investigated."
        )

        print("ALERT: DATA DRIFT DETECTED!")

    else:

        status = "NO DRIFT"

        message = "No dataset drift detected."

        print("SUCCESS: No data drift detected.")

    print("Status:", status)
    print("Time:", timestamp)
    print("Message:", message)

    # --------------------------------------------------
    # 3. LOAD EXISTING ALERT HISTORY
    # --------------------------------------------------

    if ALERT_FILE.exists():

        try:

            with open(
                ALERT_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                history = json.load(file)

        except json.JSONDecodeError as error:

            raise ValueError(
                "Existing alert history contains invalid JSON. "
                "Original file has not been overwritten."
            ) from error

        if not isinstance(history, list):

            raise ValueError(
                "Alert history must contain a JSON list."
            )

    else:

        history = []

    # --------------------------------------------------
    # 4. APPEND CURRENT ALERT
    # --------------------------------------------------

    history.append({
        "timestamp": timestamp,
        "status": status,
        "message": message
    })

    # --------------------------------------------------
    # 5. SAVE ALERT HISTORY
    # --------------------------------------------------

    ALERT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        ALERT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    print("\nAlert history saved successfully.")
    print("Total historical alerts:", len(history))
    print("============================================\n")


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

if __name__ == "__main__":
    check_drift()
