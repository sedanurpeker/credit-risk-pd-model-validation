"""Train the models, validate them and write the figures and reports."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk import decision, metrics, plots
from credit_risk.data import load_data, split
from credit_risk.models import benchmark_models
from credit_risk.scorecard import Scorecard

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"


def grade_report(loans: pd.DataFrame) -> pd.DataFrame:
    """Load the scored loans into SQLite and run the grade report."""
    with sqlite3.connect(":memory:") as connection:
        loans.to_sql("scored_loans", connection, index=False)
        return pd.read_sql((ROOT / "sql" / "grade_report.sql").read_text(encoding="utf-8"), connection)


def markdown(table: pd.DataFrame) -> str:
    """Format a table for the report."""
    cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in table.to_numpy(dtype=object)]
    lines = [list(table.columns), ["---"] * table.shape[1], *cells]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def write_report(tables: dict[str, pd.DataFrame], n_dev: int, n_hold: int) -> None:
    template = (ROOT / "credit_risk" / "report_template.md").read_text(encoding="utf-8")
    values = {name: markdown(table) for name, table in tables.items()}
    text = template.format(n_dev=n_dev, n_hold=n_hold, cutoff=decision.CUTOFF, lgd=decision.LGD,
                           scenarios=markdown(decision.SCENARIOS.reset_index(names="scenario")), **values)
    (REPORTS / "validation_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    X, y = load_data()
    X_dev, X_hold, y_dev, y_hold = split(X, y)

    scorecard = Scorecard().fit(X_dev, y_dev)
    predictions = {"Scorecard": (scorecard.predict_pd(X_dev), scorecard.predict_pd(X_hold))}
    for name, model in benchmark_models(X_dev).items():
        model.fit(X_dev, y_dev)
        predictions[name] = (model.predict_proba(X_dev)[:, 1], model.predict_proba(X_hold)[:, 1])

    rows = []
    for name, (dev, hold) in predictions.items():
        low, high = metrics.auc_interval(y_hold, hold)
        rows.append({"model": name, **metrics.evaluate(y_hold, hold), "auc_low": low, "auc_high": high,
                     "psi": metrics.psi(dev, hold)})
    summary = pd.DataFrame(rows)

    pd_hold = predictions["Scorecard"][1]
    grades = scorecard.grade(X_hold)
    backtest = metrics.backtest(grades, pd_hold, y_hold)
    cutoffs = decision.cutoff_table(y_hold, pd_hold, [0.0, decision.CUTOFF, 0.30, 0.50, 1.01])
    ecl = decision.expected_credit_loss(pd_hold, X_hold["credit_amount"], y_dev.mean())

    loans = pd.DataFrame(
        {
            "grade": grades.to_numpy(),
            "score": scorecard.score(X_hold),
            "pd": decision.rescale_pd(pd_hold, y_dev.mean(), decision.SCENARIOS.loc["Base", "default_rate"]),
            "exposure": X_hold["credit_amount"].to_numpy(),
            "ecl": ecl["Weighted"].to_numpy(),
        }
    )
    portfolio = grade_report(loans)

    tables = {
        "model_metrics": summary,
        "scorecard_points": scorecard.points_,
        "information_value": scorecard.iv_.rename("iv").rename_axis("feature").reset_index(),
        "grade_backtest": backtest,
        "cutoff_analysis": cutoffs,
        "ecl_scenarios": ecl.sum().rename("ecl").rename_axis("scenario").reset_index(),
        "grade_report": portfolio,
    }
    for name, table in tables.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")

    write_report(tables, len(X_dev), len(X_hold))

    plots.roc_and_calibration(y_hold, {name: hold for name, (_, hold) in predictions.items()}, FIGURES)
    plots.score_distribution(y_hold, scorecard.score(X_hold), FIGURES / "score_distribution.png")
    plots.backtest(backtest, FIGURES / "grade_backtest.png")
    curve = decision.cutoff_table(y_hold, pd_hold, np.linspace(0, 1, 201))
    plots.cutoff(curve, decision.CUTOFF, FIGURES / "cutoff_cost.png")


if __name__ == "__main__":
    main()
