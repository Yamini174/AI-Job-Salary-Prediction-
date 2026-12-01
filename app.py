
import streamlit as st
import pandas as pd
import pickle
import json
from pathlib import Path
from datetime import datetime, timezone
import streamlit.components.v1 as components

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Job Salary Prediction",
    page_icon="💼",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "salary_model.pkl"
LOG_FILE = BASE_DIR / "prediction_logs.csv"
DRIFT_DIR = BASE_DIR / "data_drift"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
    color: #172033;
}

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #d1d5db;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #1e293b;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #172554 !important;
    font-weight: 750;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background-color: #f1f5f9;
    color: #1e293b !important;
    font-weight: 600 !important;
    opacity: 1 !important;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background-color: #dbeafe !important;
    border: 1px solid #2563eb;
    color: #1d4ed8 !important;
}

.main-title {
    font-size: 35px;
    font-weight: 750;
    color: #172554 !important;
    margin-bottom: 5px;
}

.subtitle {
    color: #475569 !important;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 650;
    color: #263449 !important;
    margin-bottom: 5px;
}

.stApp p,
.stApp label,
.stApp [data-testid="stCaptionContainer"] {
    color: #334155;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #d1d5db;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #172033 !important;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
}

.stApp input,
.stApp textarea {
    color: #172033 !important;
    background-color: #ffffff !important;
}

.stApp [data-baseweb="select"] {
    background-color: #ffffff;
}

.stApp [data-baseweb="select"] * {
    color: #172033 !important;
}

.stApp [data-testid="stNumberInput"] input {
    color: #172033 !important;
}

[data-testid="stDataFrame"] {
    background-color: #ffffff;
}

hr {
    border-color: #d1d5db;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD PRODUCTION MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()
    model_ready = True
except Exception as error:
    model_ready = False
    st.error(f"Could not load production model: {error}")

# --------------------------------------------------
# PREDICTION LOGGING
# --------------------------------------------------

def log_prediction(input_data, predicted_salary):

    log_data = input_data.copy()

    log_data["predicted_salary"] = predicted_salary

    log_data["prediction_timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    file_exists = LOG_FILE.exists()

    log_data.to_csv(
        LOG_FILE,
        mode="a",
        header=not file_exists,
        index=False
    )

# --------------------------------------------------
# LOAD PREDICTION HISTORY
# --------------------------------------------------

def load_logs():

    if not LOG_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(LOG_FILE)
    except Exception:
        return pd.DataFrame()


logs = load_logs()

if not logs.empty and "predicted_salary" in logs.columns:
    logs["predicted_salary"] = pd.to_numeric(
        logs["predicted_salary"],
        errors="coerce"
    )

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        "<h2 style='text-align:center;color:#263449;'>💼 AI Salary</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#475569;"
        "letter-spacing:3px;font-size:10px;'>"
        "INTELLIGENCE PLATFORM</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Live Prediction",
            "Dashboard",
            "Model Analytics",
            "Drift Monitoring"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if model_ready:
        st.success("Production model is ready")
    else:
        st.error("Production model unavailable")

    st.metric("Total Predictions", len(logs))

    if not logs.empty and "predicted_salary" in logs.columns:

        average_salary = logs["predicted_salary"].mean()

        if pd.notna(average_salary):
            st.metric(
                "Average Predicted Salary",
                f"${average_salary:,.2f}"
            )

    st.divider()

    st.caption("AI Job Salary Prediction")
    st.caption("End-to-End MLOps Project")

# --------------------------------------------------
# LIVE PREDICTION PAGE
# --------------------------------------------------

if page == "Live Prediction":

    st.markdown(
        '<div class="main-title">AI Job Salary Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter job details to estimate the expected salary.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">👤 Job Information</div>',
        unsafe_allow_html=True
    )

    st.caption("Enter the job, company and employee details.")

    countries = [
        "Germany", "France", "Singapore", "China",
        "Canada", "Finland", "Austria", "Denmark",
        "Ireland", "Sweden", "Israel", "United States",
        "India", "Japan", "United Kingdom", "Australia",
        "Switzerland", "South Korea", "Netherlands", "Norway"
    ]

    job_titles = [
        "AI Architect",
        "AI Software Engineer",
        "Machine Learning Engineer",
        "Autonomous Systems Engineer",
        "Machine Learning Researcher",
        "Data Analyst",
        "NLP Engineer",
        "Data Engineer",
        "Head of AI",
        "AI Specialist",
        "AI Research Scientist",
        "Robotics Engineer",
        "AI Product Manager",
        "Principal Data Scientist",
        "Research Scientist",
        "ML Ops Engineer",
        "Data Scientist",
        "Computer Vision Engineer",
        "AI Consultant",
        "Deep Learning Engineer"
    ]

    industries = [
        "Automotive", "Retail", "Media", "Consulting",
        "Technology", "Transportation", "Real Estate",
        "Healthcare", "Manufacturing", "Finance",
        "Government", "Gaming", "Telecommunications",
        "Energy", "Education"
    ]

    with st.form("salary_prediction_form"):

        st.markdown("#### 💼 Job Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            job_title = st.selectbox(
                "Job Title",
                job_titles,
                index=5
            )

            salary_currency = st.selectbox(
                "Salary Currency",
                ["USD", "EUR", "GBP"]
            )

            experience_level = st.selectbox(
                "Experience Level",
                ["EN", "MI", "SE", "EX"],
                format_func=lambda x: {
                    "EN": "Entry-level",
                    "MI": "Mid-level",
                    "SE": "Senior",
                    "EX": "Executive"
                }[x]
            )

            employment_type = st.selectbox(
                "Employment Type",
                ["FT", "PT", "CT", "FL"],
                format_func=lambda x: {
                    "FT": "Full-time",
                    "PT": "Part-time",
                    "CT": "Contract",
                    "FL": "Freelance"
                }[x]
            )

            company_location = st.selectbox(
                "Company Location",
                countries,
                index=11
            )

            company_size = st.selectbox(
                "Company Size",
                ["S", "M", "L"],
                format_func=lambda x: {
                    "S": "Small",
                    "M": "Medium",
                    "L": "Large"
                }[x]
            )

        with col2:

            employee_residence = st.selectbox(
                "Employee Residence",
                countries,
                index=11
            )

            remote_ratio = st.selectbox(
                "Remote Ratio",
                [0, 50, 100],
                index=2,
                format_func=lambda x: f"{x}%"
            )

            education_required = st.selectbox(
                "Education Required",
                ["Associate", "Bachelor", "Master", "PhD"]
            )

            years_experience = st.number_input(
                "Years of Experience",
                min_value=0,
                max_value=19,
                value=4
            )

            industry = st.selectbox(
                "Industry",
                industries,
                index=4
            )

            job_description_length = st.number_input(
                "Job Description Length",
                min_value=500,
                max_value=2499,
                value=1500
            )

        with col3:

            benefits_score = st.number_input(
                "Benefits Score",
                min_value=5.0,
                max_value=10.0,
                value=7.5,
                step=0.1
            )

            company_name = st.text_input(
                "Company Name",
                placeholder="Enter company name"
            ).strip()

            posting_year = st.selectbox(
                "Posting Year",
                [2024, 2025, 2026],
                index=0
            )

            posting_month = st.selectbox(
                "Posting Month",
                list(range(1, 13)),
                index=3
            )

            days_to_deadline = st.number_input(
                "Days to Deadline",
                min_value=14,
                max_value=74,
                value=44
            )

            skills_count = st.selectbox(
                "Number of Required Skills",
                [3, 4, 5],
                index=1
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔮 Predict Salary",
            use_container_width=True
        )

    if submitted:

        if not model_ready:

            st.error("Production model is not available.")

        elif not company_name:

            st.error("Please enter a company name.")

        else:

            input_data = pd.DataFrame([{
                "job_title": job_title,
                "salary_currency": salary_currency,
                "experience_level": experience_level,
                "employment_type": employment_type,
                "company_location": company_location,
                "company_size": company_size,
                "employee_residence": employee_residence,
                "remote_ratio": remote_ratio,
                "education_required": education_required,
                "years_experience": years_experience,
                "industry": industry,
                "job_description_length": job_description_length,
                "benefits_score": benefits_score,
                "company_name": company_name,
                "posting_year": posting_year,
                "posting_month": posting_month,
                "days_to_deadline": days_to_deadline,
                "skills_count": skills_count
            }])

            try:

                prediction = model.predict(input_data)

                predicted_salary = float(prediction[0])

                log_prediction(
                    input_data,
                    predicted_salary
                )

                st.session_state["last_prediction"] = predicted_salary

                st.success(
                    "Salary prediction completed successfully!"
                )

                st.metric(
                    "Predicted Salary",
                    f"${predicted_salary:,.2f} USD"
                )

                st.caption("Prediction recorded successfully.")

            except Exception as error:
                st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

elif page == "Dashboard":

    st.markdown(
        '<div class="main-title">📊 Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Overview of your salary prediction activity.'
        '</div>',
        unsafe_allow_html=True
    )

    total_predictions = len(logs)

    if not logs.empty and "predicted_salary" in logs.columns:

        valid_salaries = logs["predicted_salary"].dropna()

        average_salary = (
            valid_salaries.mean()
            if not valid_salaries.empty else 0
        )

        highest_salary = (
            valid_salaries.max()
            if not valid_salaries.empty else 0
        )

        lowest_salary = (
            valid_salaries.min()
            if not valid_salaries.empty else 0
        )

    else:

        average_salary = 0
        highest_salary = 0
        lowest_salary = 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Average Salary", f"${average_salary:,.2f}")
    col3.metric("Highest Salary", f"${highest_salary:,.2f}")
    col4.metric("Lowest Salary", f"${lowest_salary:,.2f}")

    st.divider()

    st.markdown("### 📈 Prediction History")

    if not logs.empty and "predicted_salary" in logs.columns:

        chart_data = (
            logs["predicted_salary"]
            .dropna()
            .reset_index(drop=True)
        )

        if not chart_data.empty:
            st.line_chart(chart_data)

        st.markdown("### Recent Predictions")

        st.dataframe(
            logs.tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No prediction history available yet.")

# --------------------------------------------------
# MODEL ANALYTICS PAGE
# --------------------------------------------------

elif page == "Model Analytics":

    st.markdown(
        '<div class="main-title">📈 Model Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Production model information and prediction activity.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Production Model")

        if model_ready:
            st.success("Production model loaded successfully.")
        else:
            st.error("Production model unavailable.")

        st.write("Model file: `salary_model.pkl`")
        st.write("Prediction framework: Scikit-learn")

    with col2:

        st.markdown("### Prediction Activity")

        st.metric("Total Predictions", len(logs))

        if not logs.empty and "predicted_salary" in logs.columns:

            average_salary = logs["predicted_salary"].mean()

            if pd.notna(average_salary):
                st.metric(
                    "Average Predicted Salary",
                    f"${average_salary:,.2f}"
                )

    st.divider()

    st.markdown("### Model Input Features")

    features = [
        "job_title",
        "salary_currency",
        "experience_level",
        "employment_type",
        "company_location",
        "company_size",
        "employee_residence",
        "remote_ratio",
        "education_required",
        "years_experience",
        "industry",
        "job_description_length",
        "benefits_score",
        "company_name",
        "posting_year",
        "posting_month",
        "days_to_deadline",
        "skills_count"
    ]

    st.write(
        f"Total production input features: **{len(features)}**"
    )

    st.dataframe(
        pd.DataFrame({"Model Input Features": features}),
        use_container_width=True,
        hide_index=True
    )

# --------------------------------------------------
# DRIFT MONITORING PAGE
# --------------------------------------------------

elif page == "Drift Monitoring":

    st.markdown(
        '<div class="main-title">🔍 Drift Monitoring Center</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor production data drift, alerts and model input changes.'
        '</div>',
        unsafe_allow_html=True
    )

    ALERT_FILE = DRIFT_DIR / "drift_alert_history.json"

    RECENT_REPORT = (
        DRIFT_DIR / "recent_predictions_drift_report.html"
    )

    PRODUCTION_REPORT = (
        DRIFT_DIR / "production_data_drift_report.html"
    )

    # LOAD ALERT HISTORY

    alert_history = []

    if ALERT_FILE.exists():

        try:
            with open(ALERT_FILE, "r", encoding="utf-8") as file:
                alert_history = json.load(file)

            if not isinstance(alert_history, list):
                alert_history = []

        except Exception as error:
            st.error(f"Could not load alert history: {error}")

    # LATEST ALERT

    st.markdown("### 🚨 Latest Drift Alert")

    if alert_history:

        latest_alert = alert_history[-1]

        if isinstance(latest_alert, dict):

            alert_status = str(
                latest_alert.get(
                    "status",
                    latest_alert.get("alert", "Unknown")
                )
            )

            alert_message = str(
                latest_alert.get(
                    "message",
                    latest_alert.get("details", "No details available.")
                )
            )

            alert_timestamp = str(
                latest_alert.get(
                    "timestamp",
                    "Timestamp unavailable"
                )
            )

            if "detected" in alert_status.lower() or (
                "drift" in alert_status.lower()
                and "no drift" not in alert_status.lower()
                and "not detected" not in alert_status.lower()
            ):

                st.error(
                    f"⚠️ {alert_status}\n\n{alert_message}"
                )

            elif "no drift" in alert_status.lower() or (
                "not detected" in alert_status.lower()
            ):

                st.success(
                    f"✅ {alert_status}\n\n{alert_message}"
                )

            else:

                st.warning(
                    f"{alert_status}\n\n{alert_message}"
                )

            st.caption(f"Last checked: {alert_timestamp}")

        else:
            st.warning("The latest alert has an unexpected format.")

    else:

        st.info(
            "No drift alerts recorded yet. "
            "Generate a monitoring report and run drift_alert.py."
        )

    st.divider()

    # ALERT SUMMARY

    st.markdown("### 📊 Monitoring Summary")

    total_alerts = len(alert_history)

    drift_alerts = 0
    no_drift_alerts = 0

    for alert in alert_history:

        if isinstance(alert, dict):

            status = str(
                alert.get(
                    "status",
                    alert.get("alert", "")
                )
            ).lower()

            if "no drift" in status or "not detected" in status:
                no_drift_alerts += 1

            elif "drift" in status and "unknown" not in status:
                drift_alerts += 1

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Alerts", total_alerts)
    col2.metric("Drift Detected", drift_alerts)
    col3.metric("No Drift", no_drift_alerts)

    st.divider()

    # ALERT HISTORY

    st.markdown("### 📋 Drift Alert History")

    if alert_history:

        history_rows = []

        for alert in alert_history:

            if isinstance(alert, dict):

                history_rows.append({
                    "Timestamp": alert.get(
                        "timestamp",
                        "Not available"
                    ),
                    "Status": alert.get(
                        "status",
                        alert.get("alert", "Unknown")
                    ),
                    "Message": alert.get(
                        "message",
                        alert.get("details", "")
                    )
                })

        if history_rows:

            history_df = pd.DataFrame(history_rows)

            st.dataframe(
                history_df.iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info("Alert history is currently empty.")

    st.divider()

    # EVIDENTLY DRIFT REPORTS

    st.markdown("### 📈 Evidently Data Drift Reports")

    report_files = {
        "Recent Predictions Drift Report": RECENT_REPORT,
        "Production Data Drift Report": PRODUCTION_REPORT
    }

    for report_name, report_path in report_files.items():

        with st.expander(report_name, expanded=False):

            if report_path.exists():

                st.success("Report available")

                try:

                    report_html = report_path.read_text(
                        encoding="utf-8",
                        errors="ignore"
                    )

                    components.html(
                        report_html,
                        height=700,
                        scrolling=True
                    )

                except Exception as error:

                    st.error(
                        f"Could not display report: {error}"
                    )

            else:

                st.warning(
                    "Report not generated yet. "
                    "Run the corresponding Evidently monitoring script."
                )

    st.divider()

    # MONITORING COMMANDS

    st.markdown("### ⚙️ Monitoring Commands")

    st.code(
        "python data_drift/recent_predictions_drift.py\n"
        "python drift_alert.py\n"
        "python data_drift/production_drift_report.py",
        language="powershell"
    )

    st.caption(
        "Alerts are recorded locally in "
        "data_drift/drift_alert_history.json."
    )
