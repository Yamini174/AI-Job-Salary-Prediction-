
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature


# --------------------------------------------------
# 1. CONFIGURE MLFLOW
# --------------------------------------------------

tracking_uri = "sqlite:///mlflow.db"

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()

experiment_name = "AI_Job_Salary_Prediction_ML_Local"

experiment = client.get_experiment_by_name(experiment_name)

if experiment is None:
    artifact_location = Path("mlartifacts").resolve().as_uri()

    experiment_id = client.create_experiment(
        name=experiment_name,
        artifact_location=artifact_location
    )
else:
    experiment_id = experiment.experiment_id

mlflow.set_experiment(experiment_id=experiment_id)


# --------------------------------------------------
# 2. LOAD EXISTING PRODUCTION MODEL
# --------------------------------------------------

with open("salary_model.pkl", "rb") as file:
    model = pickle.load(file)


# --------------------------------------------------
# 3. LOAD ENGINEERED DATASET
# --------------------------------------------------

df = pd.read_csv("ai_job_salary_engineered.csv")

feature_columns = list(model.feature_names_in_)

X = df[feature_columns]
y = df["salary_usd"]


# --------------------------------------------------
# 4. RECREATE THE VERIFIED TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# --------------------------------------------------
# 5. EVALUATE EXISTING PRODUCTION MODEL
# --------------------------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(y_test, predictions)


# --------------------------------------------------
# 6. PREPARE MODEL SIGNATURE
# --------------------------------------------------

input_example = X_test.head(5)

sample_predictions = model.predict(input_example)

signature = infer_signature(
    input_example,
    sample_predictions
)


# --------------------------------------------------
# 7. LOG MODEL AND EVALUATION METRICS
# --------------------------------------------------

with mlflow.start_run(
    run_name="Production_Model_Evaluation"
):

    # Model parameters
    mlflow.log_param(
        "model_type",
        "RandomForestRegressor"
    )

    mlflow.log_param(
        "pipeline_type",
        "Scikit-learn Pipeline"
    )

    mlflow.log_param(
        "preprocessing",
        "ColumnTransformer"
    )

    mlflow.log_param(
        "input_features",
        len(feature_columns)
    )

    # Evaluation parameters
    mlflow.log_param(
        "evaluation_dataset",
        "ai_job_salary_engineered.csv"
    )

    mlflow.log_param(
        "test_size",
        0.20
    )

    mlflow.log_param(
        "random_state",
        42
    )

    mlflow.log_param(
        "available_dataset_records",
        len(X)
    )

    mlflow.log_param(
        "evaluation_records",
        len(X_test)
    )

    # Evaluation metrics
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Log existing production model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="salary_prediction_model",
        signature=signature,
        input_example=input_example,
        skops_trusted_types=[
            "sklearn.compose._column_transformer._RemainderColsList",
            "sklearn.tree._tree.Tree"
        ]
    )

    print("\nProduction model logged successfully!")

    print("\nEvaluation Metrics")
    print("------------------------------")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    print("\nModel Details")
    print("------------------------------")
    print("Model: RandomForestRegressor")
    print("Features:", len(feature_columns))
    print("Dataset records:", len(X))
    print("Test records:", len(X_test))

print("\nMLflow logging completed!")
