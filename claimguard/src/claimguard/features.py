# Feature engineering

import pandas as pd 
import numpy as np 

def add_features(df:pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["annual_premium"] = out["annual_premium"].replace(0, np.nan)
    out["vehicle_value_to_premium"] = out["vehicle_value"] / out["annual_premium"]
    out["is_new_policy"] = (out["polciy_tenure_months"] < 6).astype(int)
    out["is_new_vehicle"] = (out["vehicle_age_years"] < 6).astype(int)

    return out 