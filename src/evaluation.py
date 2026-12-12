"""Metrics, cross-validation and plots shared by every notebook."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance


# ---------------------------------------------------------------------------
# Deviance: how far predictions are from reality (lower is better)
# ---------------------------------------------------------------------------
def poisson_deviance(actual_rate, predicted_rate, exposure):
    return mean_poisson_deviance(actual_rate, predicted_rate, sample_weight=exposure)


def gamma_deviance(actual_amount, predicted_amount, weight):
    return mean_gamma_deviance(actual_amount, predicted_amount, sample_weight=weight)


def tweedie_deviance(actual_rate, predicted_rate, exposure, power=1.5):
    return mean_tweedie_deviance(actual_rate, predicted_rate, sample_weight=exposure, power=power)


# ---------------------------------------------------------------------------
# Ranking quality: does the model put risky policies at the top?
# ---------------------------------------------------------------------------
def lorenz_curve(actual_total, predicted_rate, exposure):
    """Sort policies from lowest to highest predicted risk.

    x = share of exposure, y = share of the real claims (or cost) they carry.
    """
    order = np.argsort(np.asarray(predicted_rate))
    actual = np.asarray(actual_total)[order]
    expo = np.asarray(exposure)[order]
    x = np.concatenate([[0], np.cumsum(expo) / expo.sum()])
    y = np.concatenate([[0], np.cumsum(actual) / actual.sum()])
    return x, y


def gini(actual_total, predicted_rate, exposure):
    """0 = no better than random, higher = better ranking."""
    x, y = lorenz_curve(actual_total, predicted_rate, exposure)
    area_under_curve = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)
    return 1 - 2 * area_under_curve


# ---------------------------------------------------------------------------
# Calibration: are the predicted amounts right on average, in every risk group?
# ---------------------------------------------------------------------------
def decile_table(actual_total, predicted_rate, exposure, n_groups=10):
    """Split policies into equal-sized risk groups and compare predicted vs actual."""
    df = pd.DataFrame({"actual": np.asarray(actual_total),
                       "predicted": np.asarray(predicted_rate) * np.asarray(exposure),
                       "exposure": np.asarray(exposure),
                       "score": np.asarray(predicted_rate)})
    df["group"] = pd.qcut(df["score"].rank(method="first"), n_groups, labels=range(1, n_groups + 1))
    table = df.groupby("group", observed=True).agg(
        exposure=("exposure", "sum"), actual=("actual", "sum"), predicted=("predicted", "sum"))
    table["actual_rate"] = table["actual"] / table["exposure"]
    table["predicted_rate"] = table["predicted"] / table["exposure"]
    table["ratio"] = table["predicted"] / table["actual"]
    return table


def max_calibration_error(table):
    """Biggest gap (in %) between predicted and actual across the risk groups."""
    return float((table["ratio"] - 1).abs().max())


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def cross_validate(df, fit_function, predict_function):
    """Train on 4 folds, predict the 5th, and repeat.

    Returns one prediction per row, always made by a model that never saw that row.
    """
    predictions = pd.Series(np.nan, index=df.index)
    for fold in sorted(df["fold"].unique()):
        train = df[df["fold"] != fold]
        valid = df[df["fold"] == fold]
        model = fit_function(train)
        predictions.loc[valid.index] = predict_function(model, valid)
    return predictions


def score_by_fold(df, predictions, score_function):
    """Apply score_function(rows, predictions_for_rows) to each fold. Returns a list."""
    scores = []
    for fold in sorted(df["fold"].unique()):
        rows = df["fold"] == fold
        scores.append(score_function(df[rows], predictions[rows]))
    return scores


def mean_and_spread(scores):
    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_lorenz(curves, title="Lorenz curves (further below the diagonal = better ranking)"):
    """curves = {'model name': (x, y)}"""
    plt.figure(figsize=(5.5, 5))
    for name, (x, y) in curves.items():
        plt.plot(x, y, label=name)
    plt.plot([0, 1], [0, 1], "k--", label="random")
    plt.xlabel("share of exposure (lowest to highest predicted risk)")
    plt.ylabel("share of actual claims / cost")
    plt.title(title, fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_calibration(tables, ylabel="rate per year"):
    """tables = {'model name': decile_table}. Plots predicted vs actual by risk group."""
    plt.figure(figsize=(6.5, 4))
    first = next(iter(tables.values()))
    plt.plot(first.index.astype(int), first["actual_rate"], "ko-", label="actual")
    for name, table in tables.items():
        plt.plot(table.index.astype(int), table["predicted_rate"], "o--", label=name)
    plt.xlabel("risk group (1 = lowest predicted risk, 10 = highest)")
    plt.ylabel(ylabel)
    plt.title("Calibration: predicted vs actual by risk group", fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.show()
