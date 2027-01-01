"""Charts for the README and the validation report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

COLORS = ["#1f5f8b", "#d1495b", "#2a9d8f", "#8a6fb0"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def roc_and_calibration(y, predictions: dict, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for color, (name, values) in zip(COLORS, predictions.items()):
        fpr, tpr, _ = roc_curve(y, values)
        ax.plot(fpr, tpr, color=color, label=f"{name}: {roc_auc_score(y, values):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve, holdout (AUC)")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, folder / "roc_curve.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for color, (name, values) in zip(COLORS, predictions.items()):
        observed, predicted = calibration_curve(y, values, n_bins=6, strategy="quantile")
        ax.plot(predicted, observed, "-o", ms=5, color=color, label=name)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Perfect calibration")
    ax.set(xlabel="Average predicted PD", ylabel="Observed bad-credit rate", title="Calibration, holdout")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, folder / "calibration_curve.png")


def score_distribution(y, scores, path: Path) -> None:
    y, scores = np.asarray(y), np.asarray(scores)
    bins = np.histogram_bin_edges(scores, 20)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for value, name, color in ((0, "Good credit", COLORS[2]), (1, "Bad credit", COLORS[1])):
        ax.hist(scores[y == value], bins, density=True, alpha=0.6, color=color, label=name)
    ax.set(xlabel="Score", ylabel="Density", title="Scorecard points, holdout")
    ax.legend(frameon=False)
    _save(fig, path)


def backtest(table, path: Path) -> None:
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    left = ax.bar(x - 0.2, 100 * table["avg_pd"], 0.38, color=COLORS[0], label="Predicted PD")
    right = ax.bar(x + 0.2, 100 * table["default_rate"], 0.38, color=COLORS[1], label="Observed bad-credit rate")
    for bars in (left, right):
        ax.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=9)
    ax.set_xticks(x, table["grade"])
    ax.set(xlabel="Rating grade", ylabel="%", title="Back-test by rating grade, holdout")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, path)


def cutoff(table, best: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(table["cutoff"], table["cost"], color=COLORS[0])
    ax.axvline(best, color=COLORS[1], ls="--", lw=1.2, label=f"Cut-off from the cost matrix: {best:.3f}")
    ax.set(xlabel="PD cut-off", ylabel="Total cost", title="Cost of the approval cut-off, holdout")
    ax.legend(frameon=False)
    _save(fig, path)
