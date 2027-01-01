"""Load the German Credit data and split it into development and holdout samples."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_FILE = DATA_DIR / "german_credit.csv"
RANDOM_STATE = 42


def load_data(path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.Series]:
    """Return the 20 predictors and the target (1 = bad credit)."""
    data = pd.read_csv(path)
    target = data.pop("credit_class")
    if not target.isin([1, 2]).all():
        raise ValueError("credit_class must be 1 (good) or 2 (bad)")
    return data, (target == 2).astype(int).rename("default")


def category_labels() -> dict[tuple[str, str], str]:
    """Return the meaning of each category code, for example A11 -> below 0 DM."""
    table = pd.read_csv(DATA_DIR / "categories.csv")
    return dict(zip(zip(table["feature"], table["code"]), table["label"]))


def split(X: pd.DataFrame, y: pd.Series):
    """70% development, 30% holdout, with the same bad-credit rate in both."""
    return train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
