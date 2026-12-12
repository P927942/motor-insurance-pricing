import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import evaluation as ev  # noqa: E402


def test_perfect_ranking_has_higher_gini_than_random():
    actual = np.array([0, 0, 0, 1, 2, 5, 0, 0, 3, 0], dtype=float)
    exposure = np.ones(10)
    perfect = ev.gini(actual, actual + 0.01, exposure)
    constant = ev.gini(actual, np.ones(10), exposure)
    assert perfect > 0.5
    assert abs(constant) < 0.5 and perfect > constant


def test_decile_table_keeps_totals():
    rng = np.random.default_rng(0)
    actual = rng.poisson(0.1, 1000).astype(float)
    predicted_rate = rng.uniform(0.05, 0.2, 1000)
    exposure = rng.uniform(0.1, 1, 1000)
    table = ev.decile_table(actual, predicted_rate, exposure)
    assert len(table) == 10
    assert np.isclose(table["actual"].sum(), actual.sum())
    assert np.isclose(table["predicted"].sum(), (predicted_rate * exposure).sum())


def test_deviance_is_zero_for_perfect_prediction():
    y = np.array([0.5, 1.0, 2.0])
    assert np.isclose(ev.gamma_deviance(y, y, np.ones(3)), 0)
    assert np.isclose(ev.poisson_deviance(y, y, np.ones(3)), 0)


def test_cross_validation_gives_one_prediction_per_row():
    import pandas as pd
    df = pd.DataFrame({"x": range(20), "fold": [i % 5 for i in range(20)]})
    predictions = ev.cross_validate(df, lambda train: train["x"].mean(),
                                    lambda model, valid: np.full(len(valid), model))
    assert predictions.notna().all() and len(predictions) == 20
