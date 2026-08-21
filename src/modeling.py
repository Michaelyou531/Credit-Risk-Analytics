"""Model construction, training, and prediction helpers."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import identify_feature_types


def split_model_data(
    model_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the stratified 80/20 train-test split used in the notebooks."""
    features = model_data.drop(columns="TARGET")
    target = model_data["TARGET"]

    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> ColumnTransformer:
    """Build the notebook-equivalent numerical and categorical preprocessing."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(numeric_features)),
            ("cat", categorical_transformer, list(categorical_features)),
        ]
    )


def build_baseline_logistic_pipeline(
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """Build the final baseline Logistic Regression pipeline."""
    classifier = LogisticRegression(
        max_iter=3000,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def build_weighted_logistic_pipeline(
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """Build the class-weighted Logistic Regression pipeline."""
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def build_random_forest_pipeline(
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """Build the Random Forest pipeline used in the notebooks."""
    classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _build_preprocessor_for_training(
    features: pd.DataFrame,
) -> ColumnTransformer:
    numeric_features, categorical_features = identify_feature_types(features)
    return build_preprocessor(numeric_features, categorical_features)


def train_baseline_logistic(
    features: pd.DataFrame,
    target: pd.Series,
) -> Pipeline:
    """Build and fit the final baseline Logistic Regression pipeline."""
    pipeline = build_baseline_logistic_pipeline(
        _build_preprocessor_for_training(features)
    )
    pipeline.fit(features, target)
    return pipeline


def train_weighted_logistic(
    features: pd.DataFrame,
    target: pd.Series,
) -> Pipeline:
    """Build and fit the weighted Logistic Regression pipeline."""
    pipeline = build_weighted_logistic_pipeline(
        _build_preprocessor_for_training(features)
    )
    pipeline.fit(features, target)
    return pipeline


def train_random_forest(
    features: pd.DataFrame,
    target: pd.Series,
) -> Pipeline:
    """Build and fit the Random Forest pipeline."""
    pipeline = build_random_forest_pipeline(
        _build_preprocessor_for_training(features)
    )
    pipeline.fit(features, target)
    return pipeline


def predict_default_probability(
    model: Pipeline,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return the predicted probability of the default class."""
    return model.predict_proba(features)[:, 1]


def predict_default_labels(
    model: Pipeline,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return model labels using its default decision rule."""
    return model.predict(features)


def classify_probabilities(
    probabilities: Sequence[float] | np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Convert default probabilities to labels at a selected threshold."""
    return (np.asarray(probabilities) >= threshold).astype(int)
