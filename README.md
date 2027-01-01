# Credit Risk PD Model and Validation

[![CI](https://github.com/sedanurpeker/credit-risk-pd-model-validation/actions/workflows/ci.yml/badge.svg)](https://github.com/sedanurpeker/credit-risk-pd-model-validation/actions/workflows/ci.yml)

Builds a credit scorecard on the German Credit data, validates its probability of default (PD) estimates and uses them for an approval cut-off and an expected credit loss example.

![Predicted PD and observed bad-credit rate by rating grade](figures/grade_backtest.png)

## Results

Holdout sample of 300 loans:

| Model | AUC | Gini | KS | Brier score |
|---|---|---|---|---|
| **Scorecard** | 0.804 | 0.608 | 0.486 | **0.159** |
| Logistic Regression, calibrated | 0.803 | 0.606 | 0.498 | 0.161 |
| Logistic Regression | 0.804 | 0.607 | 0.502 | 0.182 |
| Random Forest | 0.799 | 0.598 | 0.481 | 0.175 |

- The models rank loans equally well. The 95% interval of the scorecard AUC is 0.75 to 0.86.
- The scorecard has the lowest Brier score, and its points can be explained to a customer.
- The back-test finds no rating grade with a PD that is too low.

## What it does

1. **Scorecard:** Weight of Evidence binning, feature selection with Information Value and a logistic regression converted to points.
2. **Validation:** AUC with a bootstrap interval, Gini, KS, Brier score, calibration curve, PSI and a Jeffreys back-test for five rating grades.
3. **Cut-off:** the approval limit that follows from the cost matrix of the dataset.
4. **Expected credit loss:** a 12-month IFRS 9 example, PD x LGD x EAD, with three weighted scenarios.
5. **SQL report:** exposure, risk and expected loss by rating grade.

Sex and nationality are left out of the scorecard.

See the [validation report](reports/validation_report.md) for all results.

| Scorecard points | Approval cut-off |
|---|---|
| ![Score distribution of good and bad credits](figures/score_distribution.png) | ![Cost of each cut-off](figures/cutoff_cost.png) |

## Example from the scorecard

| Checking account | Points |
|---|---|
| Below 0 DM | 24 |
| 0 to 200 DM | 31 |
| 200 DM or more | 43 |
| No checking account | 66 |

More points mean lower risk. All bins are in [scorecard_points.csv](reports/scorecard_points.csv).

## Run locally

Requires Python 3.11 or later. The commands are for Windows Command Prompt.

```bash
git clone https://github.com/sedanurpeker/credit-risk-pd-model-validation.git
cd credit-risk-pd-model-validation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_analysis.py
```

## Tests

```bash
pip install pytest
python -m pytest
```

## Project structure

```text
├── credit_risk/       Data, models, scorecard, metrics, decisions and charts
├── data/              German Credit data and category labels
├── figures/           Charts
├── reports/           Validation report and result tables
├── sql/               Rating grade report
├── tests/             Tests
└── run_analysis.py    Runs the whole analysis
```

## Limitations

- The data has only 1,000 loans from the 1970s and no dates, so results over time cannot be tested.
- Bad credits are oversampled (30%). The loss example rescales the PDs to assumed portfolio default rates.
- The LGD, scenarios and weights are illustrative assumptions.
- This is a learning project and must not be used for real credit decisions.

## Data

Hofmann, H. (1994). [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Column names were added and the category labels were shortened.
