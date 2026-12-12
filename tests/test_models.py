import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import preprocessing as prep  # noqa: E402
from src.frequency import fit_frequency_model, predict_frequency  # noqa: E402
from src.severity import fit_severity_model, predict_severity  # noqa: E402


def fake_policies(n=3000):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "VehPower": rng.integers(4, 12, n), "VehAge": rng.integers(0, 20, n),
        "DrivAge": rng.integers(18, 80, n), "BonusMalus": rng.integers(50, 120, n),
        "VehBrand": rng.choice(["B1", "B2", "B3"], n), "VehGas": rng.choice(["Regular", "Diesel"], n),
        "Area": rng.choice(list("ABC"), n), "Density": rng.integers(1, 5000, n),
        "Region": rng.choice(["Centre", "Bretagne"], n), "Exposure": rng.uniform(0.1, 1, n)})
    df["ClaimNb"] = rng.poisson(0.1 * df["Exposure"])
    df["ClaimAmount"] = df["ClaimNb"] * rng.gamma(2, 600, n)
    return prep.add_features(df)


def test_frequency_models_give_positive_predictions():
    df = fake_policies()
    for kind in ["baseline", "glm", "gbm"]:
        predictions = predict_frequency(fit_frequency_model(df, kind), df)
        assert len(predictions) == len(df) and (predictions > 0).all()


def test_severity_models_give_positive_predictions():
    df = fake_policies()
    for kind in ["baseline", "glm", "gbm"]:
        predictions = predict_severity(fit_severity_model(df, kind), df)
        assert len(predictions) == len(df) and (predictions > 0).all()


def test_unknown_category_does_not_crash():
    df = fake_policies()
    model = fit_frequency_model(df, "glm")
    new = df.head(3).copy()
    new["Region"] = "Mars"
    assert len(predict_frequency(model, new)) == 3
