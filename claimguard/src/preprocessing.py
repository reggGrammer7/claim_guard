"""Let's clean up the data """
import claimguard.src.config as config
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pandas as pd

"""Defining the split function"""
def split_data(df):
    X = df[config.features].copy()
    y = df[config.target].astype(int)
    return X,y

def build_preprocessor(df:pd.DataFrame):
    """Defining the columns to transfer"""
    numeric_pipeline = Pipeline(
        steps=[
                ("imputer", SimpleImputer(strategy="median") )
                ("scaler", StandardScaler())
        ]
    ),
    categorical_pipeline = Pipeline(
        steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline,config.numerical_features),
            ("categorical", categorical_pipeline,config.categorical_features)
        ]
    )
