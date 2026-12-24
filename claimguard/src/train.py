import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, ridge_regression, Lasso
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from claimguard import config
from claimguard.src.features import add_features
from claimguard.preprocessing import build_preprocessor

def get_candidate_models():
    return {
        "linear_regression":LinearRegression(fit_intercept=True,n_jobs = -1),
        "ridge_regression": ridge_regression(alpha = 0.95, solver="cholesky"),
        "lasso_regression": Lasso(alpha = 0.90)
    }

def build_pipeline(model:BaseEstimator):
    return Pipeline(
        steps=[
            ("features",add_features),
            ("processor",build_preprocessor),
            ("models",model)
        ]
    )

def compare_models(X:pd.DataFrame, y:pd.Series, cv: int = config.cv_folds):
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.random_state)
    rows = []
    for name, model in get_candidate_models.items():
        scores = cross_validate(build_pipeline(model), X, y, cv = folds,
                                 scoring = [
                                    "neg_mean_absolute_error",
                                    "neg_mean_absolute_percentage_error",
                                    "neg_root_mean_squared_error",
                                    "r2",
                                    "neg_root_mean_squared_log_error", 
                                ])
        rows.append({
            "model": name,
            "mae_mean": round(-scores["test_neg_mean_absolute_error"].mean(), 4),
            "mape_mean": round(
                -scores["test_neg_mean_absolute_percentage_error"].mean(), 4
            ),
            "rmse_mean": round(-scores["test_neg_root_mean_squared_error"].mean(), 4),
            "r2_mean": round(scores["test_r2"].mean(), 4),
            "r2_std": round(scores["test_r2"].std(), 4),
            "rmsle_mean": round(
                -scores["test_neg_root_mean_squared_log_error"].mean(), 4
        ),
        })
        return pd.DataFrame(rows).sort_values("mae_mean",ascending=False).reset_index(drop=True)
