"""Frequency models: how many claims per year does a policy have?

Three kinds of model, all with the same two functions:
    model = fit_frequency_model(train, kind)      kind = "baseline", "glm" or "gbm"
    rates = predict_frequency(model, new_data)    claims per year
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline

from src import preprocessing as prep


class ConstantModel:
    """Predicts the same number for everyone. The floor every real model must beat."""

    def __init__(self, value):
        self.value = value

    def predict(self, df):
        return np.full(len(df), self.value)


def fit_frequency_model(train, kind="glm", numeric=None, categorical=None, seed=42):
    # We learn the claim RATE (claims per year) and give each policy a weight equal
    # to its exposure. This is how exposure is handled correctly in a Poisson model.
    rate = train["ClaimNb"] / train["Exposure"]
    weight = train["Exposure"]

    if kind == "baseline":
        return ConstantModel(train["ClaimNb"].sum() / train["Exposure"].sum())

    if kind == "glm":
        model = Pipeline([
            ("prepare", prep.make_glm_preprocessor(numeric, categorical)),
            ("model", PoissonRegressor(alpha=1e-4, max_iter=300)),
        ])
    elif kind == "gbm":
        preparer = prep.make_tree_preprocessor(numeric, categorical)
        n_categories = len(prep.TREE_CATEGORICAL if categorical is None else categorical)
        n_numbers = len(prep.TREE_NUMERIC if numeric is None else numeric)
        is_category = [True] * n_categories + [False] * n_numbers
        model = Pipeline([
            ("prepare", preparer),
            ("model", HistGradientBoostingRegressor(
                loss="poisson", learning_rate=0.05, max_iter=300, max_depth=4,
                min_samples_leaf=500, l2_regularization=1.0,
                categorical_features=is_category,
                early_stopping=True, n_iter_no_change=20, random_state=seed)),
        ])
    else:
        raise ValueError("kind must be 'baseline', 'glm' or 'gbm'")

    model.fit(train, rate, model__sample_weight=weight)
    return model


def predict_frequency(model, df):
    """Expected claims per year of exposure."""
    return np.asarray(model.predict(df))
