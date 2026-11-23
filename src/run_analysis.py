from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo


# ---------------------------------------------------------------------
# Configuration and folders
# ---------------------------------------------------------------------
RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

for folder in (DATA_DIR, FIG_DIR, REPORT_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def load_german_credit():
    """Download UCI German Credit data and map bad credit to target=1."""
    print("Downloading UCI German Credit dataset...")
    dataset = fetch_ucirepo(id=144)

    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()
    target = y_raw.iloc[:, 0]

    target_num = pd.to_numeric(target, errors="coerce")

    # UCI labels: 1 = good credit, 2 = bad credit.
    if target_num.notna().all() and set(target_num.unique()).issubset({1, 2}):
        y = (target_num == 2).astype(int)
    else:
        normalized = target.astype(str).str.lower().str.strip()
        good_labels = {"1", "good", "good credit", "0"}
        bad_labels = {"2", "bad", "bad credit", "default"}

        if normalized.isin(good_labels).any() and normalized.isin(bad_labels).any():
            y = normalized.isin(bad_labels).astype(int)
        else:
            raise ValueError(
                "Could not safely map target labels. "
                f"Observed labels: {sorted(normalized.unique())}"
            )

    X.columns = [str(column).strip().replace(" ", "_") for column in X.columns]
    X = X.replace(["?", "NA", "N/A", ""], np.nan)

    return X, pd.Series(y, name="default_flag")


# ---------------------------------------------------------------------
# Preprocessing and metrics
# ---------------------------------------------------------------------
def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [column for column in X.columns if column not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def calculate_psi(expected, actual, n_bins=10):
    """
    Calculate PSI using quantile bins defined by the development scores.
    This project compares a random development/holdout split, not time periods.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))

    if len(edges) < 3:
        lower = min(expected.min(), actual.min())
        upper = max(expected.max(), actual.max())
        if lower == upper:
            lower -= 1e-6
            upper += 1e-6
        edges = np.linspace(lower, upper, n_bins + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)

    expected_pct = expected_counts / expected_counts.sum()
    actual_pct = actual_counts / actual_counts.sum()

    epsilon = 1e-6
    psi_components = (actual_pct - expected_pct) * np.log(
        (actual_pct + epsilon) / (expected_pct + epsilon)
    )

    return float(psi_components.sum()), edges, expected_pct, actual_pct


def evaluate_model(name, model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    ks_value = float(np.max(true_positive_rate - false_positive_rate))

    metrics = {
        "model": name,
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_value,
        "brier_score": brier_score_loss(y_test, probabilities),
        "log_loss": log_loss(y_test, probabilities, labels=[0, 1]),
    }

    return metrics, probabilities


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------
def main():
    X, y = load_german_credit()

    print(f"Dataset shape: {X.shape}")
    print(f"Bad-credit rate: {y.mean():.3f}")
    print("Target counts:")
    print(y.value_counts().rename(index={0: "Good credit", 1: "Bad credit"}))

    # Keep the holdout sample separate from model fitting and calibration.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Base models
    logistic_regression = Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X_train)),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X_train)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # CalibratedClassifierCV performs sigmoid (Platt) calibration using
    # cross-validation on the development sample only. The holdout set is
    # not used to fit the calibrator.
    calibrated_logistic_regression = CalibratedClassifierCV(
        estimator=Pipeline(
            steps=[
                ("preprocess", make_preprocessor(X_train)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        method="sigmoid",
        cv=5,
    )

    models = {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
        "Logistic Regression (Calibrated)": calibrated_logistic_regression,
    }

    model_files = {
        "Logistic Regression": "logistic_regression.joblib",
        "Random Forest": "random_forest.joblib",
        "Logistic Regression (Calibrated)": "logistic_regression_calibrated.joblib",
    }

    results = []
    probabilities = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        metrics, test_probabilities = evaluate_model(
            name, model, X_test, y_test
        )
        results.append(metrics)
        probabilities[name] = test_probabilities

        joblib.dump(model, MODEL_DIR / model_files[name])

    metrics_df = pd.DataFrame(results).sort_values(
        "roc_auc", ascending=False
    )
    metrics_df.to_csv(REPORT_DIR / "metrics_summary.csv", index=False)

    print("\nHoldout validation metrics:")
    print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    # -----------------------------------------------------------------
    # ROC curve
    # -----------------------------------------------------------------
    plt.figure(figsize=(8, 6))
    for name, test_probabilities in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, test_probabilities)
        auc = roc_auc_score(y_test, test_probabilities)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve – Holdout Test")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curve.png", dpi=160)
    plt.close()

    # -----------------------------------------------------------------
    # Calibration curve
    # -----------------------------------------------------------------
    plt.figure(figsize=(8, 6))
    for name, test_probabilities in probabilities.items():
        fraction_positive, mean_predicted = calibration_curve(
            y_test,
            test_probabilities,
            n_bins=8,
            strategy="quantile",
        )
        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=name,
        )

    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean predicted PD")
    plt.ylabel("Observed bad-credit rate")
    plt.title("Calibration Curve – Holdout Test")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "calibration_curve.png", dpi=160)
    plt.close()

    # -----------------------------------------------------------------
    # Score distribution and PSI for all three models
    # -----------------------------------------------------------------
    psi_rows = []

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    for axis, (name, model) in zip(axes, models.items()):
        development_scores = model.predict_proba(X_train)[:, 1]
        holdout_scores = probabilities[name]

        psi_value, edges, expected_pct, actual_pct = calculate_psi(
            development_scores, holdout_scores
        )

        psi_rows.append(
            {
                "model": name,
                "psi_train_vs_test": psi_value,
            }
        )

        axis.hist(
            development_scores,
            bins=20,
            alpha=0.5,
            density=True,
            label="Development",
        )
        axis.hist(
            holdout_scores,
            bins=20,
            alpha=0.5,
            density=True,
            label="Holdout",
        )
        axis.set_title(f"{name}\nPSI={psi_value:.4f}", fontsize=9)
        axis.set_xlabel("Predicted PD")
        axis.legend(fontsize=8)

        print(f"{name} train-vs-test score PSI: {psi_value:.4f}")

    axes[0].set_ylabel("Density")
    fig.suptitle("Development vs Holdout PD Score Distributions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "score_distribution.png", dpi=160)
    plt.close(fig)

    psi_df = pd.DataFrame(psi_rows)
    psi_df.to_csv(REPORT_DIR / "psi_summary.csv", index=False)

    # PSI bin comparison for the original Logistic Regression model
    primary_name = "Logistic Regression"
    primary_development_scores = models[primary_name].predict_proba(X_train)[:, 1]
    primary_holdout_scores = probabilities[primary_name]

    primary_psi, _, expected_pct, actual_pct = calculate_psi(
        primary_development_scores,
        primary_holdout_scores,
    )

    labels = [f"Bin {index + 1}" for index in range(len(expected_pct))]
    positions = np.arange(len(labels))
    bar_width = 0.38

    plt.figure(figsize=(10, 6))
    plt.bar(
        positions - bar_width / 2,
        expected_pct,
        bar_width,
        label="Development",
    )
    plt.bar(
        positions + bar_width / 2,
        actual_pct,
        bar_width,
        label="Holdout",
    )
    plt.xticks(positions, labels, rotation=45)
    plt.ylabel("Share of observations")
    plt.title(
        "PD Score Distribution by Bin – Logistic Regression "
        f"(PSI={primary_psi:.3f})"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "psi_score_bins.png", dpi=160)
    plt.close()

    # -----------------------------------------------------------------
    # Validation report
    # -----------------------------------------------------------------
    metrics_by_name = metrics_df.set_index("model")
    best = metrics_df.iloc[0]

    logit = metrics_by_name.loc["Logistic Regression"]
    rf = metrics_by_name.loc["Random Forest"]
    calibrated = metrics_by_name.loc["Logistic Regression (Calibrated)"]

    psi_by_name = psi_df.set_index("model")["psi_train_vs_test"]
    psi_logit = psi_by_name.loc["Logistic Regression"]
    psi_rf = psi_by_name.loc["Random Forest"]
    psi_calibrated = psi_by_name.loc["Logistic Regression (Calibrated)"]

    report = f"""# Credit Risk PD Model – Validation Report

## 1. Executive summary

This educational study develops Probability of Default (PD) classifiers using the UCI Statlog German Credit dataset. Three models are compared: Logistic Regression, Random Forest, and Logistic Regression with sigmoid calibration. The holdout sample contains {len(y_test)} observations and its observed bad-credit rate is {y_test.mean():.1%}.

The highest holdout ROC AUC in this run is achieved by **{best['model']}** (AUC {best['roc_auc']:.3f}, Gini {best['gini']:.3f}, KS {best['ks']:.3f}). These are sample-specific results and should not be generalized beyond this dataset.

## 2. Data and target

- Source: UCI Statlog (German Credit Data), dataset ID 144.
- Observations: {len(X)}.
- Predictors: {X.shape[1]}.
- Target mapping: original class 1 (good credit) → 0; original class 2 (bad credit) → 1.
- Overall bad-credit share: {y.mean():.1%}.
- Split: 70% development / 30% holdout, stratified, random state {RANDOM_STATE}.

The dataset is small and historical. The supplied class label is used as a bad-credit proxy; it is not independently verified against a regulatory default definition or a specified 12-month performance window.

## 3. Methodology

Numeric predictors are median-imputed and standardized. Categorical predictors are imputed using the most frequent category and one-hot encoded. Preprocessing is fitted within each model pipeline on development data only.

Models:
- Logistic Regression with class weighting.
- Random Forest with class weighting and a minimum leaf size of 5.
- Calibrated Logistic Regression using sigmoid (Platt) calibration with 5-fold cross-validation on the development sample only.

The holdout test sample is not used to fit the models or the calibration mapping. No hyperparameter tuning was performed.

## 4. Discrimination and predictive performance

| Model | ROC AUC | Gini | KS | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | {logit['roc_auc']:.4f} | {logit['gini']:.4f} | {logit['ks']:.4f} | {logit['brier_score']:.4f} | {logit['log_loss']:.4f} |
| Random Forest | {rf['roc_auc']:.4f} | {rf['gini']:.4f} | {rf['ks']:.4f} | {rf['brier_score']:.4f} | {rf['log_loss']:.4f} |
| Logistic Regression (Calibrated) | {calibrated['roc_auc']:.4f} | {calibrated['gini']:.4f} | {calibrated['ks']:.4f} | {calibrated['brier_score']:.4f} | {calibrated['log_loss']:.4f} |

AUC measures ranking discrimination. Gini is calculated as 2 × AUC − 1. KS is the maximum vertical distance between the cumulative distributions of predicted PD for bad and good cases. Brier score and log loss assess probability quality, not just ranking.

![ROC curve](../figures/roc_curve.png)

## 5. Calibration

The calibration plot compares average predicted PD with observed bad-credit frequency across quantile-based bins. A curve near the diagonal indicates better calibration. The holdout sample is small, so bin-level observed rates may be noisy.

Sigmoid calibration is fitted using cross-validation on the development sample. It is not guaranteed to improve calibration on every holdout sample; the Brier score, log loss, and calibration plot should be reviewed together.

![Calibration curve](../figures/calibration_curve.png)

## 6. Stability – Population Stability Index

| Model | Development-vs-holdout score PSI |
|---|---:|
| Logistic Regression | {psi_logit:.4f} |
| Random Forest | {psi_rf:.4f} |
| Logistic Regression (Calibrated) | {psi_calibrated:.4f} |

PSI compares development and holdout predicted-score distributions using development quantile bins. Common screening heuristics sometimes classify PSI below 0.10 as low, 0.10–0.25 as moderate, and above 0.25 as high; these are not universal thresholds.

**Critical limitation:** this dataset has no meaningful time index. Therefore, the reported PSI is only a random-split score-distribution comparison. It does not establish temporal population stability, covariate drift, or ongoing portfolio stability.

![Score distribution](../figures/score_distribution.png)

![PSI bins](../figures/psi_score_bins.png)

## 7. Validation findings and limitations

1. Discrimination should be assessed using AUC, Gini, and KS together; no single metric is sufficient.
2. Calibration should be reviewed separately because good ranking does not guarantee accurate PD estimates.
3. Sigmoid calibration is an additional calibration approach, not proof that the resulting PD estimates are fully calibrated.
4. The dataset has only {len(X)} rows, limiting statistical confidence and subgroup analysis.
5. A random split may not represent out-of-time performance.
6. No external validation, reject-inference analysis, fairness assessment, explainability review, or independent implementation verification was performed.
7. The dataset is historical and may not represent current applicants, economic conditions, underwriting policy, or product mix.
8. Before any real lending use, the model would require a clearly defined default outcome and observation/performance windows, representative development and out-of-time samples, robust calibration, monitoring, governance, and independent validation.

## 8. Overall conclusion

This project demonstrates an educational workflow for PD model development and selected validation tests. It is suitable as a portfolio demonstration of Python-based credit-risk analytics, but **it is not a production model validation and must not be used to make real credit decisions**.

The model choice should consider discrimination and probability calibration together. The model with the highest AUC is not automatically the best PD model.

## 9. Reproducibility

Run `python src/run_analysis.py` from the repository root. Metrics, plots, model files, and this report are generated from the downloaded data at runtime. Random state: {RANDOM_STATE}.
"""

    (REPORT_DIR / "validation_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\nCompleted successfully.")
    print(f"Report: {REPORT_DIR / 'validation_report.md'}")
    print(f"Metrics: {REPORT_DIR / 'metrics_summary.csv'}")
    print(f"PSI: {REPORT_DIR / 'psi_summary.csv'}")
    print(f"Figures: {FIG_DIR}")
    print(f"Models: {MODEL_DIR}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
