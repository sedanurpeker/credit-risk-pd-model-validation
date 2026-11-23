# Credit Risk PD Model – Validation Report

## 1. Executive summary

This educational study develops Probability of Default (PD) classifiers using the UCI Statlog German Credit dataset. Three models are compared: Logistic Regression, Random Forest, and Logistic Regression with sigmoid calibration. The holdout sample contains 300 observations and its observed bad-credit rate is 30.0%.

The highest holdout ROC AUC in this run is achieved by **Logistic Regression** (AUC 0.804, Gini 0.607, KS 0.502). These are sample-specific results and should not be generalized beyond this dataset.

## 2. Data and target

- Source: UCI Statlog (German Credit Data), dataset ID 144.
- Observations: 1000.
- Predictors: 20.
- Target mapping: original class 1 (good credit) → 0; original class 2 (bad credit) → 1.
- Overall bad-credit share: 30.0%.
- Split: 70% development / 30% holdout, stratified, random state 42.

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
| Logistic Regression | 0.8037 | 0.6074 | 0.5016 | 0.1819 | 0.5402 |
| Random Forest | 0.7992 | 0.5983 | 0.4810 | 0.1753 | 0.5276 |
| Logistic Regression (Calibrated) | 0.8031 | 0.6062 | 0.4984 | 0.1606 | 0.4889 |

AUC measures ranking discrimination. Gini is calculated as 2 × AUC − 1. KS is the maximum vertical distance between the cumulative distributions of predicted PD for bad and good cases. Brier score and log loss assess probability quality, not just ranking.

![ROC curve](../figures/roc_curve.png)

## 5. Calibration

The calibration plot compares average predicted PD with observed bad-credit frequency across quantile-based bins. A curve near the diagonal indicates better calibration. The holdout sample is small, so bin-level observed rates may be noisy.

Sigmoid calibration is fitted using cross-validation on the development sample. It is not guaranteed to improve calibration on every holdout sample; the Brier score, log loss, and calibration plot should be reviewed together.

![Calibration curve](../figures/calibration_curve.png)

## 6. Stability – Population Stability Index

| Model | Development-vs-holdout score PSI |
|---|---:|
| Logistic Regression | 0.0347 |
| Random Forest | 0.0990 |
| Logistic Regression (Calibrated) | 0.0346 |

PSI compares development and holdout predicted-score distributions using development quantile bins. Common screening heuristics sometimes classify PSI below 0.10 as low, 0.10–0.25 as moderate, and above 0.25 as high; these are not universal thresholds.

**Critical limitation:** this dataset has no meaningful time index. Therefore, the reported PSI is only a random-split score-distribution comparison. It does not establish temporal population stability, covariate drift, or ongoing portfolio stability.

![Score distribution](../figures/score_distribution.png)

![PSI bins](../figures/psi_score_bins.png)

## 7. Validation findings and limitations

1. Discrimination should be assessed using AUC, Gini, and KS together; no single metric is sufficient.
2. Calibration should be reviewed separately because good ranking does not guarantee accurate PD estimates.
3. Sigmoid calibration is an additional calibration approach, not proof that the resulting PD estimates are fully calibrated.
4. The dataset has only 1000 rows, limiting statistical confidence and subgroup analysis.
5. A random split may not represent out-of-time performance.
6. No external validation, reject-inference analysis, fairness assessment, explainability review, or independent implementation verification was performed.
7. The dataset is historical and may not represent current applicants, economic conditions, underwriting policy, or product mix.
8. Before any real lending use, the model would require a clearly defined default outcome and observation/performance windows, representative development and out-of-time samples, robust calibration, monitoring, governance, and independent validation.

## 8. Overall conclusion

This project demonstrates an educational workflow for PD model development and selected validation tests. It is suitable as a portfolio demonstration of Python-based credit-risk analytics, but **it is not a production model validation and must not be used to make real credit decisions**.

The model choice should consider discrimination and probability calibration together. The model with the highest AUC is not automatically the best PD model.

## 9. Reproducibility

Run `python src/run_analysis.py` from the repository root. Metrics, plots, model files, and this report are generated from the downloaded data at runtime. Random state: 42.
