"""Benchmark PD models."""

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import RANDOM_STATE


def _pipeline(X: pd.DataFrame, model) -> Pipeline:
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def benchmark_models(X: pd.DataFrame) -> dict:
    def logistic():
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)

    forest = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return {
        "Logistic Regression": _pipeline(X, logistic()),
        # Balanced class weights push the PDs up, so they are calibrated afterwards.
        "Logistic Regression (calibrated)": CalibratedClassifierCV(
            _pipeline(X, logistic()), method="sigmoid", cv=5
        ),
        "Random Forest": _pipeline(X, forest),
    }
