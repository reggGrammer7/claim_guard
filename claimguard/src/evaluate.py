import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    r2_score,
    root_mean_squared_log_error
)
# Defininng metrics 
def compute_mertrics(y_true,y_pred):
    metrics = pd.DataFrame ({
        "mean_absolute_error":mean_absolute_error(y_true, y_pred),
        "mean_absolute_percentage_error":mean_absolute_percentage_error(y_true, y_pred),
        "root_mean_squared_error":root_mean_squared_error(y_true, y_pred),
        "r2_score":r2_score(y_true, y_pred),
        "root_mean_squared_log_error":root_mean_squared_log_error(y_true, y_pred)
    })
    return metrics


"""Selecting the best model from the computed ones """

