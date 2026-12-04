# AI Job Salary Prediction - End-to-End MLOps Project

## 1. Project Overview

AI Job Salary Prediction is a machine learning application that predicts job salaries based on job-related information such as job title, experience level, employment type, company location, education requirements, company size, and other relevant features.

This project demonstrates an end-to-end Machine Learning Operations (MLOps) workflow, covering data preprocessing, model training, experiment tracking, data versioning, automated testing, application deployment, production monitoring, and controlled model retraining.

The application provides a user-friendly interface built with Streamlit.

## 2. Project Objectives

- Predict job salaries using machine learning.
- Build a reusable machine learning pipeline.
- Track experiments and model artifacts using MLflow.
- Manage dataset versions using DVC and Google Drive.
- Automate testing using GitHub Actions.
- Deploy the prediction application using Streamlit.
- Containerize the application using Docker.
- Monitor production data for potential data drift.
- Generate drift alerts and maintain alert history.
- Evaluate candidate models before replacing the production model.
- Maintain project documentation and reproducibility.

## 3. Technologies and Tools Used

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Web Application | Streamlit |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Remote Storage | Google Drive |
| Testing | Pytest |
| Continuous Integration | GitHub Actions |
| Containerization | Docker |
| Data Drift Monitoring | Evidently and custom Python scripts |
| Version Control | Git and GitHub |

## 4. Machine Learning Model

The project uses a Random Forest Regressor within a Scikit-learn Pipeline to predict job salaries.

The pipeline includes:

- ColumnTransformer for handling different feature types.
- StandardScaler for numerical feature preprocessing.
- OneHotEncoder for categorical feature encoding.
- Random Forest Regressor for salary prediction.

### 4.1 Input Features

The model uses 18 input features.

**Categorical Features (10):**

1. job_title
2. salary_currency
3. experience_level
4. employment_type
5. company_location
6. company_size
7. employee_residence
8. education_required
9. industry
10. company_name

**Numerical Features (8):**

1. remote_ratio
2. years_experience
3. job_description_length
4. benefits_score
5. posting_year
6. posting_month
7. days_to_deadline
8. skills_count

**Target Variable:** Salary

## 5. End-to-End MLOps Workflow

### Stage 1 - Data Preprocessing and Feature Engineering

- Prepared the dataset for machine learning.
- Performed data cleaning and preprocessing.
- Created engineered features for model training.
- Prepared numerical and categorical features.

### Stage 2 - Model Training and Evaluation

- Trained a Random Forest Regression model.
- Evaluated model performance using regression metrics.
- Prepared the trained model for application integration.

### Stage 3 - MLflow Experiment Tracking

- Configured MLflow for experiment tracking.
- Created experiments to organize machine learning runs.
- Recorded experiment parameters and metrics.

### Stage 4 - MLflow Model Logging

- Logged the trained model and related artifacts.
- Maintained model information through MLflow.
- Used the MLflow tracking interface to inspect experiments.

### Stage 5 - DVC Data Versioning

- Initialized DVC in the project.
- Tracked the processed datasets and feature files.
- Created DVC pointer files for the tracked datasets.
- Configured Google Drive as the DVC remote storage.
- Uploaded four tracked data files successfully.
- Verified remote synchronization.

Verification command:

```bash
dvc status -c
```

Result:

```text
Cache and remote 'myremote' are in sync.
```

### Stage 6 - Unit Testing

- Created automated tests using Pytest.
- Tested important model-related functionality.
- Executed the five model tests successfully.

Test result: 5 tests passed.

Command:

```bash
python -m pytest -v tests
```

### Stage 7 - Continuous Integration

- Configured GitHub Actions for automated testing.
- Created a CI workflow.
- Executed the workflow successfully.
- Used automated testing to validate project changes.

Latest successful CI run:

- Workflow: MLOps CI Pipeline
- Commit: `7f4daa1`
- Status: Successful

### Stage 8 - Production Prediction Logging

- Integrated prediction logging into the Streamlit application.
- Recorded prediction information in CSV files.
- Included relevant input details and prediction timestamps.
- Verified that prediction records were saved successfully.

### Stage 9 - Production Data Drift Monitoring

- Implemented data drift monitoring scripts.
- Compared reference data with recent production prediction inputs.
- Generated data drift reports.
- Used monitoring results to identify potential changes in incoming data.

Note: Drift results depend on the reference dataset and the size and characteristics of the production sample. A drift warning does not automatically indicate poor model performance.

### Stage 10 - Drift Alert System

- Implemented a custom drift alert mechanism.
- Recorded alert information in a JSON history file.
- Generated and maintained drift-related reports.

The current alert mechanism stores alerts locally. Email and SMS notifications are not implemented.

### Stage 11 - Controlled Model Retraining

- Created a candidate model retraining process.
- Evaluated the candidate model using a consistent train-test split.
- Compared the candidate model with the existing production model.
- Implemented a model acceptance and rejection decision process.

**Model Comparison Results**

| Evaluation Metric | Production Model | Candidate Model |
|---|---:|---:|
| MAE | 7,679.90 | 15,070.01 |
| RMSE | 10,329.54 | 21,073.50 |
| R-squared | 0.9707 | 0.8782 |

The candidate model produced higher MAE and RMSE values and a lower R-squared value than the production model.

**Decision: REJECTED**

The candidate model was rejected because its evaluation results were worse than those of the existing production model. The original production model was preserved without replacement.

### Stage 12 - Docker Containerization

- Created a Dockerfile for the Streamlit application.
- Configured the application to run inside a Docker container.
- Built the Docker image successfully.
- Started the application using Docker.
- Tested the application through the local container URL.

Docker build command:

```bash
docker build -t ai-job-salary-prediction .
```

Docker run command:

```bash
docker run -d -p 8502:8501 --name salary-prediction-app ai-job-salary-prediction
```

Application URL:

```text
http://localhost:8502
```

### Stage 13 - DVC Google Drive Remote Storage

- Installed the DVC Google Drive integration.
- Created and configured a Google Cloud OAuth application.
- Added the Google account as a test user.
- Configured the Google Drive remote in DVC.
- Authenticated successfully with Google.
- Uploaded four tracked data files.
- Verified that the local cache and remote storage were synchronized.

The configured remote is named:

```text
myremote
```

### Stage 14 - Project Documentation

- Created this README file.
- Documented the project objectives and technologies.
- Described the machine learning workflow.
- Documented the MLOps implementation stages.
- Added model comparison results and execution instructions.

## 6. Project Structure

The following is a simplified representation of the project structure.

```text
AI_Job_Salary_Prediction/
|
|-- app.py
|-- salary_model.pkl
|-- requirements.txt
|-- requirements-mlops.txt
|-- Dockerfile
|-- .dockerignore
|-- README.md
|
|-- ai_job_dataset.csv
|-- ai_job_dataset.csv.dvc
|-- ai_job_salary_engineered.csv
|-- ai_job_salary_engineered.csv.dvc
|-- X_features.csv
|-- X_features.csv.dvc
|-- y_target.csv
|-- y_target.csv.dvc
|
|-- data_drift/
|   |-- production_drift_report.py
|   |-- recent_predictions_drift.py
|   |-- drift_alert_history.json
|
|-- tests/
|   |-- test_model.py
|
|-- .github/
|   |-- workflows/
|       |-- mlops-ci.yml
|
|-- retrain_model.py
|-- compare_candidate.py
|-- retraining_decision.py
|-- mlflow_test.py
```

Note: This is a simplified structure. Other supporting scripts, configuration files, datasets, and generated reports may also be present.

## 7. Installation and Setup

### Step 1 - Clone the Repository

```bash
git clone https://github.com/Yamini174/AI-Job-Salary-Prediction-.git
```

Navigate to the cloned project directory:

```bash
cd AI-Job-Salary-Prediction-
```

### Step 2 - Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use this command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3 - Install Application Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the application dependencies:

```bash
pip install -r requirements.txt
```

The application requirements include:

- Streamlit
- Scikit-learn 1.6.1
- NumPy 2.4.6
- Pandas 3.1.1
- SciPy 1.17.1

### Step 4 - Install MLOps Dependencies

Install MLflow:

```bash
pip install -r requirements-mlops.txt
```

Install DVC and Google Drive integration:

```bash
pip install dvc==3.67.1 dvc-gdrive==3.0.1
```

Install Evidently:

```bash
pip install evidently==0.7.23
```

### Step 5 - Run the Streamlit Application

Start the application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

### Step 6 - Run Unit Tests

Execute the model tests:

```bash
python -m pytest -v tests
```

The tests validate:

- Production model file availability.
- Successful model loading.
- Model prediction functionality.
- Expected model features.
- Ability to generate a prediction.

### Step 7 - Check DVC Remote Status

Run:

```bash
dvc status -c
```

The configured Google Drive remote may require Google authentication.

### Step 8 - Run Using Docker

Make sure Docker Desktop is running.

Build the Docker image:

```bash
docker build -t ai-job-salary-prediction .
```

Start the container:

```bash
docker run -d -p 8502:8501 --name salary-prediction-app ai-job-salary-prediction
```

Open the application:

```text
http://localhost:8502
```

Check the running container:

```bash
docker ps
```

Stop the container:

```bash
docker stop salary-prediction-app
```

Start the existing container again:

```bash
docker start salary-prediction-app
```

### Step 9 - Access MLflow

To launch the MLflow tracking interface when using the local tracking configuration:

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

The MLflow interface displays available experiment tracking information associated with the configured tracking store.

## 8. Important Notes

- Python 3.11 is used for this project.
- The production model is preserved when a candidate model performs worse.
- The CI workflow runs the tests inside the `tests` directory.
- DVC remote access requires the configured Google Drive authentication.
- The Dockerfile installs application dependencies from `requirements.txt`. MLOps dependencies are installed separately.
- Production logs and drift reports are generated by the application and monitoring scripts.
- Drift warnings should be interpreted using the available reference data and production sample size.

## 9. Future Improvements

- Add automated model retraining pipelines.
- Implement scheduled production drift monitoring.
- Add email notifications for important drift alerts.
- Introduce model performance monitoring with verified ground-truth data.
- Improve deployment automation.
- Add cloud-based application deployment.
- Implement model registry and production model version management.

## 10. Author

**AI Job Salary Prediction - End-to-End MLOps Project**

GitHub Repository:

https://github.com/Yamini174/AI-Job-Salary-Prediction-
