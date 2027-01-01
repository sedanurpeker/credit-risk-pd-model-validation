"""Validation metrics: discrimination, calibration and stability."""

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_statistic(y, pd_values) -> float:
    """Largest gap between the cumulative score distributions of bad and good loans."""
    fpr, tpr, _ = roc_curve(y, pd_values)
    return float(np.max(tpr - fpr))


def evaluate(y, pd_values) -> dict:
    auc = roc_auc_score(y, pd_values)
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y, pd_values),
        "brier": brier_score_loss(y, pd_values),
        "log_loss": log_loss(y, pd_values),
    }


def auc_interval(y, pd_values, n_samples: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap confidence interval of the AUC."""
    y, pd_values = np.asarray(y), np.asarray(pd_values)
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < n_samples:
        rows = rng.integers(0, len(y), len(y))
        if 0 < y[rows].sum() < len(rows):
            values.append(roc_auc_score(y[rows], pd_values[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def psi(expected, actual, n_bins: int = 10) -> float:
    """Population Stability Index over quantile bins of the expected scores."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected_share = np.histogram(expected, edges)[0] / len(expected)
    actual_share = np.histogram(actual, edges)[0] / len(actual)
    eps = 1e-6
    return float(
        np.sum((actual_share - expected_share) * np.log((actual_share + eps) / (expected_share + eps)))
    )


def jeffreys_p_value(pd_value: float, loans: int, defaults: int) -> float:
    """Chance that the true default rate is at or below the PD. A low value means the PD is too low."""
    return float(beta.cdf(pd_value, defaults + 0.5, loans - defaults + 0.5))


def backtest(grades: pd.Series, pd_values, y) -> pd.DataFrame:
    """Compare the average PD of each rating grade with the observed default rate."""
    data = pd.DataFrame({"grade": np.asarray(grades), "pd": np.asarray(pd_values), "default": np.asarray(y)})
    table = data.groupby("grade").agg(
        loans=("default", "size"),
        defaults=("default", "sum"),
        avg_pd=("pd", "mean"),
        default_rate=("default", "mean"),
    )
    table["p_value"] = [
        jeffreys_p_value(row.avg_pd, int(row.loans), int(row.defaults)) for row in table.itertuples()
    ]
    table["result"] = np.where(table["p_value"] < 0.05, "PD too low", "OK")
    return table.reset_index()
