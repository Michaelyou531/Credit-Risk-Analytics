"""Cleaning and feature engineering for credit risk modeling."""

import numpy as np
import pandas as pd


DAYS_EMPLOYED_SENTINEL = 365243

ENGINEERED_FEATURES = [
    "AGE_YEARS",
    "EMPLOYED_YEARS",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_ANNUITY_RATIO",
    "INCOME_PER_PERSON",
    "CREDIT_GOODS_RATIO",
    "EMPLOYED_AGE_RATIO",
]

FEATURES_TO_DROP = [
    "SK_ID_CURR",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "AMT_GOODS_PRICE",
    "EMPLOYED_AGE_RATIO",
]


def _handle_days_employed_anomaly_inplace(data: pd.DataFrame) -> None:
    anomaly_mask = data["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
    data["DAYS_EMPLOYED_ANOM"] = anomaly_mask.astype(int)
    data.loc[anomaly_mask, "DAYS_EMPLOYED"] = np.nan


def handle_days_employed_anomaly(data: pd.DataFrame) -> pd.DataFrame:
    """Flag the employment sentinel and replace it with NaN."""
    cleaned = data.copy()
    _handle_days_employed_anomaly_inplace(cleaned)
    return cleaned


def _add_engineered_features_inplace(data: pd.DataFrame) -> None:
    data["AGE_YEARS"] = -data["DAYS_BIRTH"] / 365.25
    data["EMPLOYED_YEARS"] = -data["DAYS_EMPLOYED"] / 365.25

    data["CREDIT_INCOME_RATIO"] = (
        data["AMT_CREDIT"]
        / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )
    data["ANNUITY_INCOME_RATIO"] = (
        data["AMT_ANNUITY"]
        / data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )
    data["CREDIT_ANNUITY_RATIO"] = (
        data["AMT_CREDIT"]
        / data["AMT_ANNUITY"].replace(0, np.nan)
    )
    data["INCOME_PER_PERSON"] = (
        data["AMT_INCOME_TOTAL"]
        / data["CNT_FAM_MEMBERS"].replace(0, np.nan)
    )
    data["CREDIT_GOODS_RATIO"] = (
        data["AMT_CREDIT"]
        / data["AMT_GOODS_PRICE"].replace(0, np.nan)
    )
    data["EMPLOYED_AGE_RATIO"] = (
        data["EMPLOYED_YEARS"]
        / data["AGE_YEARS"].replace(0, np.nan)
    )


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the eight engineered features used in the notebooks."""
    featured = data.copy()
    _add_engineered_features_inplace(featured)
    return featured


def prepare_modeling_data(data: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning, add engineered features, and drop fixed columns."""
    model_data = data.copy()
    _handle_days_employed_anomaly_inplace(model_data)
    _add_engineered_features_inplace(model_data)
    model_data.drop(columns=FEATURES_TO_DROP, inplace=True)
    return model_data


def identify_feature_types(
    features: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Return numerical and categorical feature names by dtype."""
    numeric_features = features.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_features = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    return numeric_features, categorical_features
