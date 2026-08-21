"""Lightweight business risk analysis helpers."""

from collections.abc import Sequence

import pandas as pd
from sklearn.pipeline import Pipeline


RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
DEFAULT_LGD = 0.45
DEFAULT_LGD_SCENARIOS = (0.25, 0.45, 0.65)


def extract_logistic_coefficients(model: Pipeline) -> pd.DataFrame:
    """Return transformed feature names and Logistic Regression coefficients."""
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]

    return pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient": coefficients,
        }
    )


def assign_risk_level(pd_value: float) -> str:
    """Assign the low, medium, or high risk segment used in the notebook."""
    if pd_value < 0.10:
        return "Low Risk"
    if pd_value < 0.30:
        return "Medium Risk"
    return "High Risk"


def add_risk_levels(
    data: pd.DataFrame,
    probability_column: str = "baseline_PD",
    output_column: str = "risk_level",
) -> pd.DataFrame:
    """Return a copy of prediction data with its risk segment added."""
    segmented = data.copy()
    segmented[output_column] = segmented[probability_column].apply(
        assign_risk_level
    )
    return segmented


def summarize_risk_segments(
    data: pd.DataFrame,
    actual_column: str = "actual_default",
    risk_column: str = "risk_level",
) -> pd.DataFrame:
    """Summarize customer counts and observed default rates by segment."""
    summary = data.groupby(risk_column)[actual_column].agg(
        customers="count",
        default_rate="mean",
    )
    return summary.reindex(RISK_ORDER)


def calculate_expected_loss(
    data: pd.DataFrame,
    pd_column: str = "PD",
    ead_column: str = "EAD",
    lgd: float = DEFAULT_LGD,
) -> pd.DataFrame:
    """Add LGD and Expected Loss using EL = PD * LGD * EAD."""
    risk_data = data.copy()
    risk_data["LGD"] = lgd
    risk_data["EXPECTED_LOSS"] = (
        risk_data[pd_column]
        * risk_data["LGD"]
        * risk_data[ead_column]
    )
    return risk_data


def analyze_lgd_scenarios(
    data: pd.DataFrame,
    lgd_scenarios: Sequence[float] = DEFAULT_LGD_SCENARIOS,
    pd_column: str = "PD",
    ead_column: str = "EAD",
) -> pd.DataFrame:
    """Calculate portfolio Expected Loss across the notebook LGD scenarios."""
    total_ead = data[ead_column].sum()
    rows = []

    for lgd in lgd_scenarios:
        portfolio_expected_loss = (
            data[pd_column] * lgd * data[ead_column]
        ).sum()
        rows.append(
            {
                "LGD": lgd,
                "Portfolio_Expected_Loss": portfolio_expected_loss,
                "Expected_Loss_Rate": portfolio_expected_loss / total_ead,
            }
        )

    return pd.DataFrame(rows)
