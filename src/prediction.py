"""Putting the models together: price a policy, save and load models."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import TweedieRegressor
from sklearn.pipeline import Pipeline

from src import preprocessing as prep
from src.frequency import predict_frequency
from src.severity import predict_severity

MODEL_FOLDER = prep.ROOT / "models"


def pure_premium(frequency_model, severity_model, df):
    """Expected claim cost per year = claims per year x cost per claim."""
    return predict_frequency(frequency_model, df) * predict_severity(severity_model, df)


def save_model(model, name):
    MODEL_FOLDER.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FOLDER / f"{name}.joblib")


def load_model(name):
    return joblib.load(MODEL_FOLDER / f"{name}.joblib")


# Which saved models make up each option offered in the app
MODEL_PAIRS = {
    "glm": ("frequency_glm", "severity_glm"),           # explainable: Poisson GLM x Gamma GLM
    "gbm": ("frequency_gbm", "severity_baseline"),      # best result: boosting x average claim cost
}


def price_policies(prepared_rows, kind="gbm"):
    """Frequency, severity and yearly cost for rows that went through prepare_new_policy."""
    frequency_name, severity_name = MODEL_PAIRS[kind]
    frequency = predict_frequency(load_model(frequency_name), prepared_rows)
    severity = predict_severity(load_model(severity_name), prepared_rows)
    return frequency, severity, frequency * severity


def price_one_policy(inputs, kind="gbm"):
    """Used by the app. 'inputs' is a dictionary with the policy details.

    Returns expected claims per year, expected cost per claim and expected yearly cost.
    """
    row = prep.prepare_new_policy(inputs, prep.load_config())
    frequency, severity, premium = price_policies(row, kind)
    return {"frequency": frequency[0], "severity": severity[0], "premium": premium[0]}


def premium_by_driver_age(inputs, kind="gbm"):
    """Yearly cost for the same policy at different driver ages (for the app chart)."""
    config = prep.load_config()
    ages = list(range(18, 91, 2))
    rows = pd.concat([prep.prepare_new_policy({**inputs, "DrivAge": age}, config) for age in ages])
    return pd.Series(price_policies(rows, kind)[2], index=ages)


def fit_tweedie_model(train, power=1.5):
    """Alternative: learn the yearly claim COST directly, without splitting it in two models.

    Useful as a cross-check of 'frequency x severity'.
    """
    cost_rate = train["ClaimAmount"] / train["Exposure"]
    model = Pipeline([
        ("prepare", prep.make_glm_preprocessor()),
        ("model", TweedieRegressor(power=power, link="log", alpha=1e-4, max_iter=300)),
    ])
    model.fit(train, cost_rate, model__sample_weight=train["Exposure"])
    return model
