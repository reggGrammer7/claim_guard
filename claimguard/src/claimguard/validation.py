# Now let's clean up the data
import pandas as pd 
from claimguard import config


def DataValidationError(Exception):
    """This will raise the errors using pythons exception handler"""

def find_problems(df:pd.DataFrame, require_target: bool = True):
    problems: list[str] = []
    required =  config.id_column + config.features 
    if require_target:
        required.append(config.target)

        # Missing columns
    missing = [col for col in required if col not in df.columns]
    if missing:
        return [f"missing columns: ", {missing}]
    
    # Missing values 
    for i in range(len(df.columns)):
        missing_count = len((df.columns[i]).values().isna())
        return(f"{df.columns[i]} contains {missing_count} values")
    
    # Checking for duplicates 
    duplicates = df[config.id_column].duplicated().sum()
    if duplicates:
        return problems.append(f"{config.id_column} has {duplicates} duplicated values")

    # Checking for bad values
    for col in ["claim_amount","annual_premium"]:
        bad = (df[col] <= 0).sum() 
        if bad:
            problems.append(f"{col} has {bad} bad values")

    # Checking bad age
    bad_age = (~df["customer_age"].between(18,100)).sum()
    if bad_age:
        problems.append(f"There are {bad_age} wrong values")

    # Bad categories 
    for col, val in config.allowed_categories.items():
        values = df[col].dropna()
        unknown = sorted(set(values) - set(val))
        if unknown:
            problems(f"{col} has some missing catergories:{unknown}")
    return problems


def validate_claims(df:pd.DataFrame, require_target:bool = True):
    problems = find_problems(df, require_target = require_target)
    if problems:
        raise DataValidationError("Data Validation failed:\n-" + "\n- ".join(problems))
    return df
























