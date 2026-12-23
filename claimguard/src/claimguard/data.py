# creating the data
import numpy as np 
import pandas as pd
from claimguard import config

def make_data(n_row:int = 5000, seed: int = config.random_state) -> pd.DataFrame:

    # Numerical variables 
    rng = np.random.default_rng(seed)
    id_column = np.arange(1,n_row+1)
    customer_age = rng.integers(18,100, size=n_row)
    vehicle_age_years = rng.integers(1,20, size=n_row)
    vehicle_value = rng.gamma(shape=20,scale=8,size=n_row)
    annual_premium = rng.gamma(shape=5,scale=10,size=n_row)
    policy_tenure_months = rng.integers(1,24, size=n_row)
    num_prior_claims = rng.poisson(lam=2, size=n_row)
    deductible = rng.choice([250, 500, 1000, 2000],replace=True, size=n_row)

    # Categorical Variables 
    incident_type = rng.choice(config.allowed_categories["incident_type"],
                                size = n_row, p = [0.2,0.3,0.2,0.1,0.2])
    damage_severity = rng.choice(config.allowed_categories["damage_severity"], 
                                 size = n_row, p = [0.3,0.4,0.25, 0.05])
    region = rng.choice(config.allowed_categories["region"], 
                                 size = n_row, p = [0.3,0.2,0.25, 0.25])
    police_report_filed = rng.choice(config.allowed_categories["police_report_filed"], 
                                 size = n_row, p = [0.5,0.5])
    # Creating missing values 
    vehicle_age_years = vehicle_age_years[rng.random(n_row)<0.03] = np.nan
    region = region[rng.random(n_row)<0.02] = None
    target = (1.3
              + 0.2 * (customer_age - 40)
              + 0.02 * vehicle_age_years
              + 0.02 * vehicle_value
              + 0.05 * annual_premium
              + 0.08 * policy_tenure_months
              + 0.09 * num_prior_claims
              + 0.03 * (incident_type == "theft")
              )
    return pd.DataFrame(
        {
            "claim_id" : id_column,
            "customer_age":customer_age,
            "vehicle_age_years":vehicle_age_years,
            "vehicle_value":vehicle_value,
            "annual_premium":annual_premium,
            "policy_tenure_months":policy_tenure_months,
            "num_prior_claims":num_prior_claims,
            "deductible":deductible,
            "incident_type":incident_type,
            "damage_severity":damage_severity,
            "region":region,
            "police_report_filed":police_report_filed,
            "target" : target

        }
    )
        

    
