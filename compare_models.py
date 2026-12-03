import pickle
import pandas as pd
import numpy as np

# Load production model
with open("salary_model.pkl", "rb") as f:
    model1 = pickle.load(f)

# Load second saved model
with open(
    "ai_job_salary_model.pkl/ai_job_salary_model (1).pkl",
    "rb"
) as f:
    model2 = pickle.load(f)

# Load the same sample input
X = pd.read_csv("X_features.csv")

# Predict using both models
pred1 = model1.predict(X.head(10))
pred2 = model2.predict(X.head(10))

print("First model predictions:")
print(pred1)

print("\nSecond model predictions:")
print(pred2)

print("\nAre predictions identical?")
print(np.allclose(pred1, pred2))

print("\nMaximum prediction difference:")
print(np.max(np.abs(pred1 - pred2)))