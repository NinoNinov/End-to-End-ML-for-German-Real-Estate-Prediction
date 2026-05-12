from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    TargetEncoder,
)
from xgboost import XGBRegressor

from src import config


def _bool_to_float(X):
    return np.asarray(X).astype(float)


bool_to_int = FunctionTransformer(
    _bool_to_float,
    feature_names_out="one-to-one",
    validate=False,
)


def build_lift_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), config.LIFT_NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.LIFT_CATEGORICAL,
            ),
            (
                "cat_high",
                TargetEncoder(target_type="binary", random_state=config.RANDOM_STATE),
                config.LIFT_HIGHCARD_CATEGORICAL,
            ),
            ("bool", bool_to_int, config.LIFT_BOOLEAN),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("imputer", SimpleImputer(strategy="median")),
            ("pca", PCA(n_components=config.LIFT_PCA_N)),
            ("clf", GradientBoostingClassifier(**config.GB_CLASSIFIER_PARAMS)),
        ]
    )


def build_baserent_pipeline() -> TransformedTargetRegressor:
    preprocess = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), config.BASERENT_NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.BASERENT_CATEGORICAL,
            ),
            (
                "cat_high",
                TargetEncoder(target_type="continuous", random_state=config.RANDOM_STATE),
                config.BASERENT_HIGHCARD_CATEGORICAL,
            ),
            ("bool", bool_to_int, config.BASERENT_BOOLEAN),
        ],
        remainder="drop",
    )
    # v2: removed PCA — tree-based models don't benefit from PCA, and with
    # geographic OHE features it actively destroys signal (notebook used PCA
    # because it was sharing the pipeline with linear models too).
    # Also removed PolynomialFeatures — XGBoost handles non-linear interactions natively.
    inner = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", XGBRegressor(**config.XGB_REGRESSOR_PARAMS)),
        ]
    )
    return TransformedTargetRegressor(
        regressor=inner,
        func=np.log1p,
        inverse_func=np.expm1,
    )
