from pathlib import Path
import os 

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = Path(os.getenv("claim_guard_project", PROJECT_ROOT/"data"/"raw"/"claim_guard" ))
MODELS_PATH = Path(os.getenv("claim_guard_models", PROJECT_ROOT/"models" ))
DB_PATH = Path(os.getenv("claim_guard_db", PROJECT_ROOT/"logs"/"predictions_db" ))

id_column = "claim_id"
target = "claim_amount"

numerical_features = [
    "customer_age",
    "vehicle_age_years",
    "vehicle_value",
    "annual_premium",
    "polciy_tenure_months",
    "num_prior_claims",
    "deductible"
]

categorical_features = [
    "incident_type",
    "damage_severity",
    "region",
    "police_report_filed"
]

allowed_caterogies = {
    "incident_type" : ["collision", "theft","fire","vandalism", "weather"],
    "damage_severity" : ["minor","moderate","severe", "total_loss"],
    "region" : ["north","south","west","east"],
    "police_report_filed": ["yes","no"]
}

engineered_features = [
    "vehicle_value_to_premium",
    "is_new_vehicle",
    "is_new_policy"
]
features = categorical_features + numerical_features
random_state = 42
test_size = 0.2
cv_folds = 5

psi_drift = 0.25
psi_warning = 0.10