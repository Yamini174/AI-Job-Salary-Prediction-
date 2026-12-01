
import json
from datetime import datetime

decision = {
    "date": datetime.now().isoformat(),
    "production_model": "salary_model.pkl",
    "candidate_model": "salary_model_candidate.pkl",
    "evaluation": {
        "production": {
            "MAE": 7679.90,
            "RMSE": 10329.54,
            "R2": 0.9707
        },
        "candidate": {
            "MAE": 15070.01,
            "RMSE": 21073.50,
            "R2": 0.8782
        }
    },
    "decision": "REJECTED",
    "reason": "Candidate model performed worse than production model.",
    "production_model_changed": False
}

with open("retraining_decision.json", "w") as file:
    json.dump(decision, file, indent=4)

print("Retraining decision recorded successfully!")
print("Decision: REJECTED")
print("Production model remains unchanged.")
