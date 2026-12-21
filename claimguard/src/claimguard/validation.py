# Now let's clean up the data
import pandas as pd 
from claimguard import config

def find_problems(df:pd.DataFrame, require_target: bool = True):
    problems: list[str] = []
    required =  config.id_column + config.features 
    if require_target:
        required.append(config.target)
    missing = [col for col in required if col not in df.columns]
    if missing:
        return [f"missing columns: ", {missing}]


























