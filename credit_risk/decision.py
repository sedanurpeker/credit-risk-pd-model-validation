"""Use the PDs: approval cut-off and expected credit loss."""

import numpy as np
import pandas as pd

# Cost matrix of the dataset: approving a bad loan costs 5, rejecting a good loan costs 1.
COST_BAD_APPROVED = 5
COST_GOOD_REJECTED = 1
# Rejecting is cheaper when PD * 5 > (1 - PD) * 1.
CUTOFF = COST_GOOD_REJECTED / (COST_GOOD_REJECTED + COST_BAD_APPROVED)

# Illustrative assumptions, not estimates from this data.
LGD = 0.45
SCENARIOS = pd.DataFrame(
    {"default_rate": [0.04, 0.05, 0.08], "weight": [0.2, 0.5, 0.3]},
    index=["Optimistic", "Base", "Pessimistic"],
)


def cutoff_table(y, pd_values, cutoffs) -> pd.DataFrame:
    y, pd_values = np.asarray(y), np.asarray(pd_values)
    rows = []
    for cutoff in cutoffs:
        approved = pd_values < cutoff
        bad_approved = int((approved & (y == 1)).sum())
        good_rejected = int((~approved & (y == 0)).sum())
        rows.append(
            {
                "cutoff": cutoff,
                "approval_rate": approved.mean(),
                "bad_rate_approved": bad_approved / approved.sum() if approved.any() else 0.0,
                "cost": bad_approved * COST_BAD_APPROVED + good_rejected * COST_GOOD_REJECTED,
            }
        )
    return pd.DataFrame(rows)


def rescale_pd(pd_values, sample_rate: float, target_rate: float) -> np.ndarray:
    """Move PDs from the bad-credit rate of the sample to the default rate of a portfolio."""
    pd_values = np.asarray(pd_values, dtype=float)
    bad = pd_values * target_rate / sample_rate
    good = (1 - pd_values) * (1 - target_rate) / (1 - sample_rate)
    return bad / (bad + good)


def expected_credit_loss(pd_values, exposure, sample_rate: float) -> pd.DataFrame:
    """12-month ECL (IFRS 9 Stage 1) for each scenario and weighted by probability.

    ECL = PD x LGD x EAD. Discounting is left out.
    """
    exposure = np.asarray(exposure, dtype=float)
    result = pd.DataFrame(
        {
            name: rescale_pd(pd_values, sample_rate, row.default_rate) * LGD * exposure
            for name, row in SCENARIOS.iterrows()
        }
    )
    result["Weighted"] = result[SCENARIOS.index] @ SCENARIOS["weight"]
    return result
