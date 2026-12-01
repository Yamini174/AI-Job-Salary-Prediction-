
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("AI_Job_Salary_Prediction_ML")

with mlflow.start_run(run_name="MLflow_Tracking_Test"):

    mlflow.log_param("project", "AI Job Salary Prediction")
    mlflow.log_param("model_type", "Random Forest")

    mlflow.log_metric("test_score", 0.85)

    print("MLflow run logged successfully!")
