"""Classical models for predicting the final grade (G3)."""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from xgboost import XGBRegressor

from src.preprocess import RANDOM_STATE


def get_regressors():
    return {
        # Always predicts the mean grade: the score any real model has to beat
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }
