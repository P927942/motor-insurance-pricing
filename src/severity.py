"""Severity models: how much does a claim cost, if there is one?

Trained only on policies that had at least one paid claim.
    model = fit_severity_model(train, kind)      kind = "baseline", "glm" or "gbm"
    cost  = predict_severity(model, new_data)    average cost of one claim
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import Pipeline

from src import preprocessing as prep
from src.frequency import ConstantModel


def fit_severity_model(train, kind="glm", seed=42):
    claims = train[train["ClaimNb"] > 0]
    # Target = average cost per claim of the policy. A policy with 2 claims counts twice.
    average_cost = claims["ClaimAmount"] / claims["ClaimNb"]
    weight = claims["ClaimNb"]

    if kind == "baseline":
        return ConstantModel(claims["ClaimAmount"].sum() / claims["ClaimNb"].sum())

    if kind == "glm":
        model = Pipeline([
            ("prepare", prep.make_glm_preprocessor()),
            ("model", GammaRegressor(alpha=1.0, max_iter=300)),  # strong shrinkage: little data
        ])
    elif kind == "gbm":
        is_category = [True] * len(prep.TREE_CATEGORICAL) + [False] * len(prep.TREE_NUMERIC)
        model = Pipeline([
            ("prepare", prep.make_tree_preprocessor()),
            ("model", HistGradientBoostingRegressor(
                loss="gamma", learning_rate=0.03, max_iter=100, max_depth=3,
                min_samples_leaf=300, l2_regularization=10.0,
                categorical_features=is_category, random_state=seed)),
        ])
    else:
        raise ValueError("kind must be 'baseline', 'glm' or 'gbm'")

    model.fit(claims, average_cost, model__sample_weight=weight)
    return model


def predict_severity(model, df):
    """Expected cost of one claim (can be asked for any policy, claim or not)."""
    return np.asarray(model.predict(df))
