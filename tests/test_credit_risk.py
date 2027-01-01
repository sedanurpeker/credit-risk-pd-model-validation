import numpy as np
import pandas as pd
import pytest

from credit_risk import decision, metrics
from credit_risk.data import load_data, split
from credit_risk.scorecard import EXCLUDED, GRADES, PDO, TARGET_ODDS, TARGET_SCORE, Scorecard
from run_analysis import grade_report


@pytest.fixture(scope="module")
def samples():
    return split(*load_data())


@pytest.fixture(scope="module")
def scorecard(samples):
    X_dev, _, y_dev, _ = samples
    return Scorecard().fit(X_dev, y_dev)


def test_data_has_the_expected_size_and_bad_rate():
    X, y = load_data()
    assert X.shape == (1000, 20)
    assert y.mean() == pytest.approx(0.30)
    assert not X.isna().any().any()


def test_ks_and_gini_for_a_perfect_and_a_useless_model():
    y = [0, 0, 1, 1]
    assert metrics.ks_statistic(y, [0.1, 0.2, 0.8, 0.9]) == 1
    assert metrics.evaluate(y, [0.1, 0.2, 0.8, 0.9])["gini"] == 1
    assert metrics.evaluate(y, [0.5, 0.5, 0.5, 0.5])["gini"] == 0


def test_psi_is_zero_for_equal_samples_and_grows_with_a_shift():
    scores = np.random.default_rng(0).normal(size=2000)
    assert metrics.psi(scores, scores) == pytest.approx(0)
    assert metrics.psi(scores, scores + 1) > metrics.psi(scores, scores + 0.2) > 0


def test_backtest_flags_a_pd_that_is_too_low():
    grades = pd.Series(["A"] * 100 + ["B"] * 100)
    y = [1] * 20 + [0] * 80 + [1] * 20 + [0] * 80
    table = metrics.backtest(grades, [0.05] * 100 + [0.20] * 100, y)
    assert table["result"].tolist() == ["PD too low", "OK"]


def test_scorecard_excludes_sex_and_nationality(scorecard):
    assert not set(EXCLUDED) & set(scorecard.features_)
    assert not set(EXCLUDED) & set(scorecard.iv_.index)


def test_points_match_the_pd(scorecard, samples):
    X_hold = samples[1]
    pd_values = scorecard.predict_pd(X_hold)
    exact = TARGET_SCORE + PDO * np.log2((1 - pd_values) / pd_values / TARGET_ODDS)
    # Each feature is rounded to whole points, so the totals differ by a few points at most.
    assert np.abs(scorecard.score(X_hold) - exact).max() <= len(scorecard.features_) / 2 + 1


def test_scorecard_handles_an_unseen_category(scorecard, samples):
    row = samples[1].head(1).copy()
    row["purpose"] = "A47"
    assert 0 < scorecard.predict_pd(row)[0] < 1
    assert scorecard.score(row)[0] > 0


def test_default_rate_rises_with_the_grade(scorecard, samples):
    _, X_hold, _, y_hold = samples
    rates = y_hold.groupby(scorecard.grade(X_hold)).mean()
    assert rates.index.tolist() == GRADES
    assert rates.is_monotonic_increasing


def test_cutoff_costs():
    table = decision.cutoff_table([0, 0, 1], [0.1, 0.6, 0.4], [0.0, 0.5, 1.01])
    assert table["cost"].tolist() == [2, 6, 5]


def test_rescaled_pds_have_the_target_rate():
    assert decision.rescale_pd([0.30], 0.30, 0.05)[0] == pytest.approx(0.05)
    assert decision.rescale_pd([0.20], 0.30, 0.30)[0] == pytest.approx(0.20)


def test_expected_credit_loss():
    ecl = decision.expected_credit_loss([0.30], [1000], sample_rate=0.30)
    assert ecl.loc[0, "Base"] == pytest.approx(0.05 * 0.45 * 1000)
    assert ecl.loc[0, "Weighted"] == pytest.approx((0.2 * 0.04 + 0.5 * 0.05 + 0.3 * 0.08) * 450)
    assert decision.SCENARIOS["weight"].sum() == pytest.approx(1)


def test_sql_report_matches_the_loans():
    loans = pd.DataFrame(
        {"grade": ["A", "A", "B"], "score": [610, 590, 500], "pd": [0.01, 0.03, 0.10],
         "exposure": [100, 200, 300], "ecl": [1.0, 2.0, 15.0]}
    )
    report = grade_report(loans).set_index("grade")
    assert report["loans"].tolist() == [2, 1]
    assert report["exposure_share_pct"].tolist() == [50, 50]
    assert report.loc["A", "avg_pd_pct"] == 2
    assert report.loc["B", "coverage_pct"] == 5
