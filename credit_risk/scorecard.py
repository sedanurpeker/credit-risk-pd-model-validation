"""Points-based scorecard built with Weight of Evidence (WoE) and logistic regression."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .data import category_labels

# Sex and nationality must not influence a credit decision.
EXCLUDED = ("personal_status_sex", "foreign_worker")
MIN_IV = 0.02
TARGET_SCORE = 600
TARGET_ODDS = 30  # 600 points means 30 good loans for each bad loan
PDO = 20  # points that double the odds
GRADES = ["A", "B", "C", "D", "E"]


class Scorecard:
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        columns = [column for column in X.columns if column not in EXCLUDED]
        self.edges_ = {
            column: self._find_edges(X[column], y)
            for column in columns
            if pd.api.types.is_numeric_dtype(X[column])
        }
        self.woe_, iv = {}, {}
        for column in columns:
            self.woe_[column], iv[column] = self._woe_table(self._bin(X, column), y)
        self.iv_ = pd.Series(iv).sort_values(ascending=False)

        selected = self.iv_[self.iv_ >= MIN_IV].index.tolist()
        while True:
            model = LogisticRegression(max_iter=2000).fit(self._to_woe(X, selected), y)
            # Higher WoE means lower risk, so a positive coefficient contradicts the data.
            wrong = [c for c, coef in zip(selected, model.coef_[0]) if coef >= 0]
            if not wrong:
                break
            selected.remove(min(wrong, key=self.iv_.get))
        self.features_, self.model_ = selected, model
        self._build_points()

        # Grades split the development sample into five groups of similar size.
        cuts = np.quantile(self.predict_pd(X), [0.2, 0.4, 0.6, 0.8])
        self.grade_edges_ = [-np.inf, *cuts, np.inf]
        return self

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._to_woe(X, self.features_))[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Total points of each loan, using the rounded points in the scorecard."""
        total = np.zeros(len(X))
        for column in self.features_:
            points = self.points_[self.points_["feature"] == column].set_index("bin")["points"]
            total += self._bin(X, column).map(points).fillna(self.neutral_points_).to_numpy(dtype=float)
        return total.round().astype(int)

    def grade(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(
            pd.cut(self.predict_pd(X), self.grade_edges_, labels=GRADES).astype(str), index=X.index
        )

    @staticmethod
    def _find_edges(values: pd.Series, y: pd.Series) -> list[float]:
        tree = DecisionTreeClassifier(max_leaf_nodes=4, min_samples_leaf=0.07, random_state=42)
        tree.fit(values.to_frame(), y)
        cuts = sorted(tree.tree_.threshold[tree.tree_.feature >= 0])
        return [-np.inf, *cuts, np.inf]

    def _bin(self, X: pd.DataFrame, column: str) -> pd.Series:
        if column in self.edges_:
            return pd.cut(X[column], self.edges_[column]).astype(str)
        return X[column].astype(str)

    @staticmethod
    def _woe_table(bins: pd.Series, y: pd.Series) -> tuple[dict, float]:
        """WoE = ln(share of good loans / share of bad loans) for each bin."""
        counts = pd.crosstab(bins, y).reindex(columns=[0, 1], fill_value=0) + 0.5
        shares = counts / counts.sum()
        woe = np.log(shares[0] / shares[1])
        return woe.to_dict(), float(((shares[0] - shares[1]) * woe).sum())

    def _to_woe(self, X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        # A category that was not in the development sample gets the neutral value 0.
        return pd.DataFrame(
            {c: self._bin(X, c).map(self.woe_[c]).astype(float).fillna(0.0) for c in columns},
            index=X.index,
        )

    def _ordered_bins(self, column: str) -> list[tuple[str, float]]:
        bins = list(self.woe_[column].items())
        if column in self.edges_:
            bins.sort(key=lambda item: float(item[0].split(",")[1].rstrip("]")))
        return bins

    def _build_points(self) -> None:
        factor = PDO / np.log(2)
        offset = TARGET_SCORE - factor * np.log(TARGET_ODDS)
        n = len(self.features_)
        base = (offset - factor * self.model_.intercept_[0]) / n
        self.neutral_points_ = round(base)
        labels = category_labels()
        rows = [
            {"feature": column, "bin": name, "label": labels.get((column, name), name), "woe": round(woe, 3), "points": round(base - factor * coef * woe)}
            for column, coef in zip(self.features_, self.model_.coef_[0])
            for name, woe in self._ordered_bins(column)
        ]
        self.points_ = pd.DataFrame(rows)
