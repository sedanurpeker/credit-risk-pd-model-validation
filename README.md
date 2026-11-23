<div align="center">

# Credit Risk PD Model Validation
### Probability of Default (PD) Modeling & Model Validation

An end-to-end credit risk modeling project that estimates the Probability of Default (PD) using the UCI German Credit dataset and evaluates model performance through discrimination, calibration, and stability metrics.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Statistical%20Analysis-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Data%20Visualization-4C72B0)
![License](https://img.shields.io/badge/License-Academic%20Project-lightgrey)

</div>

---

## English

### Overview

This project develops and validates **Probability of Default (PD)** models using the **UCI Statlog (German Credit) dataset**. It compares Logistic Regression and Random Forest models, and applies sigmoid (Platt) calibration to Logistic Regression to improve the quality of predicted probabilities.

The project focuses on model validation practices commonly used in credit risk analytics, including **ROC AUC, Gini, KS, Brier Score, Log Loss, calibration curves, and Population Stability Index (PSI)**.

### Key Features

- **Credit risk data preparation** — load and inspect the German Credit dataset, prepare predictors, and map bad-credit observations to a binary default target
- **PD model development** — train Logistic Regression and Random Forest classifiers
- **Probability calibration** — apply sigmoid (Platt) calibration to Logistic Regression using 5-fold cross-validation on development data
- **Discrimination analysis** — calculate ROC AUC, Gini coefficient, and KS statistic
- **Calibration assessment** — compare predicted PD values with observed bad-credit rates using calibration curves, Brier Score, and Log Loss
- **Stability assessment** — calculate PSI by comparing development and holdout predicted-score distributions
- **Automated reporting** — generate validation metrics, visualizations, and a Markdown validation report
- **Model persistence** — save fitted models as Joblib artifacts

### Model Performance

Holdout results from the current run:

| Model | ROC AUC | Gini | KS | Brier Score | Log Loss | PSI* |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8037 | 0.6074 | 0.5016 | 0.1819 | 0.5402 | 0.0347 |
| Random Forest | 0.7992 | 0.5983 | 0.4810 | 0.1753 | 0.5276 | 0.0990 |
| Calibrated Logistic Regression | 0.8031 | 0.6062 | 0.4984 | **0.1606** | **0.4889** | 0.0346 |

\*PSI in this project compares the development and random holdout score distributions. It is **not** a time-based population stability measurement.

The calibrated Logistic Regression model achieved lower Brier Score and Log Loss than the uncalibrated Logistic Regression model in this holdout run, while maintaining a very similar AUC. Calibration should still be assessed with the plotted curve and, ideally, on larger and out-of-time samples.

### Validation Visualizations

#### ROC Curve
![ROC Curve](figures/roc_curve.png)

#### Calibration Curve
![Calibration Curve](figures/calibration_curve.png)

#### Development vs Holdout PD Score Distributions
![Score Distribution](figures/score_distribution.png)

#### PSI by Score Bin
![PSI Score Bins](figures/psi_score_bins.png)

### Dataset

- **Source:** UCI Machine Learning Repository – Statlog (German Credit Data)
- **Dataset ID:** 144
- **Observations:** 1,000
- **Predictors:** 20
- **Target:** Good credit / Bad credit
- **Target mapping:** Good credit = 0, Bad credit = 1
- **Bad-credit share:** 30%

Dataset page: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

### Methodology

1. Retrieve the German Credit dataset from the UCI Machine Learning Repository.
2. Map the original target into a binary bad-credit indicator (`default_flag`).
3. Split the data into development (70%) and holdout (30%) samples using stratified sampling.
4. Build preprocessing pipelines:
   - Numeric features: median imputation and standard scaling.
   - Categorical features: most-frequent imputation and one-hot encoding.
5. Train Logistic Regression and Random Forest models.
6. Calibrate Logistic Regression probabilities using sigmoid calibration with 5-fold cross-validation on the development sample.
7. Evaluate holdout discrimination, probability quality, calibration, and score-distribution stability.
8. Export plots, CSV metrics, model artifacts, and the validation report.

### Metrics Explained

| Metric | Description |
|---|---|
| ROC AUC | Measures the model's ability to rank bad-credit cases above good-credit cases |
| Gini | Calculated as `2 × AUC − 1` |
| KS | Maximum separation between cumulative score distributions of bad and good cases |
| Brier Score | Mean squared error of predicted probabilities; lower is better |
| Log Loss | Probability-based loss that penalizes confident incorrect predictions; lower is better |
| Calibration Curve | Compares average predicted PD with the observed bad-credit rate |
| PSI | Measures the difference between two score distributions using fixed bins |

### Project Structure

```text
credit-risk-pd-model-validation/
│
├── data/
├── figures/
│   ├── roc_curve.png
│   ├── calibration_curve.png
│   ├── score_distribution.png
│   └── psi_score_bins.png
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── logistic_regression_calibrated.joblib
│
├── reports/
│   ├── validation_report.md
│   ├── metrics_summary.csv
│   └── psi_summary.csv
│
├── src/
│   └── run_analysis.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/sedanurpeker/credit-risk-pd-model-validation.git
cd credit-risk-pd-model-validation

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run the analysis
python src/run_analysis.py
```

The script downloads the dataset from UCI on the first run. Internet access is required.

### Validation Notes & Limitations

- The German Credit dataset is small (1,000 observations) and historical; results should be interpreted as an educational benchmark.
- The dataset target is used as a bad-credit proxy. It is not independently verified against a regulatory default definition or a specified 12-month performance window.
- A stratified random split is used because the dataset does not provide a suitable time index. Therefore, out-of-time validation cannot be performed with this dataset.
- PSI compares random development and holdout score distributions. It does not demonstrate temporal portfolio stability or ongoing population drift.
- Calibration results are sample-dependent. A lower Brier Score or Log Loss does not, by itself, prove perfect calibration.
- No external validation, fairness assessment, reject-inference analysis, or independent implementation verification was performed.
- The project is an educational portfolio demonstration and **must not be used to make real credit decisions**.

### License & Academic Use

This repository is an educational project created for portfolio and learning purposes. The dataset is provided by the UCI Machine Learning Repository; refer to the dataset page for its terms of use and citation details.

---

## Türkçe

### Proje Hakkında

Bu proje, **UCI German Credit** veri setini kullanarak müşterilerin temerrüde düşme olasılığını (**Probability of Default – PD**) tahmin eden modeller geliştirir ve bu modellerin performansını kredi riski model validasyonu metrikleriyle değerlendirir.

Logistic Regression ve Random Forest modelleri karşılaştırılmış; Logistic Regression modeli ayrıca Sigmoid (Platt Scaling) yöntemiyle kalibre edilmiştir.

### Öne Çıkan Özellikler

- German Credit veri setinin indirilmesi ve hazırlanması
- Logistic Regression ve Random Forest ile PD modeli geliştirme
- 5 katlı çapraz doğrulama ile Sigmoid (Platt) kalibrasyonu
- ROC AUC, Gini ve KS hesaplamaları
- Calibration Curve, Brier Score ve Log Loss analizi
- Geliştirme ve holdout örneklemleri arasında PSI hesaplaması
- Grafiklerin, CSV metriklerinin ve validasyon raporunun otomatik oluşturulması
- Eğitilmiş modellerin Joblib formatında kaydedilmesi

### Önemli Metodoloji Notu

German Credit veri setinde uygun bir tarih alanı bulunmadığından PSI, zamana göre değil rastgele ayrılmış geliştirme ve holdout örneklemlerinin tahmin skorları arasında hesaplanmıştır. Bu nedenle sonuçlar gerçek portföyün zaman içindeki kararlılığını kanıtlamaz.

Bu çalışma eğitim ve portföy gösterimi amaçlıdır; gerçek kredi kararlarında kullanılmak üzere tasarlanmamıştır.
