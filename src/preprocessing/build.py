"""Preprocessor and pipeline construction for IntelliML.

Numeric features are median-imputed and standard-scaled; categorical
features are most-frequent-imputed and one-hot encoded with unknown
categories ignored. Pipelines are plain sklearn ``Pipeline`` objects
unless a sampler is involved, in which case the caller should use
``imblearn.pipeline.Pipeline`` instead (see ``make_pipeline``).
"""

from typing import List, Optional

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric: List[str], categorical: List[str]
) -> ColumnTransformer:
    """Build a ColumnTransformer for the given feature lists.

    Numeric pipeline: ``SimpleImputer(strategy="median")`` followed by
    ``StandardScaler``. Categorical pipeline:
    ``SimpleImputer(strategy="most_frequent")`` followed by
    ``OneHotEncoder(handle_unknown="ignore")``. Either list may be
    empty; an empty list simply produces no transformer for that type.
    """
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers)


def make_pipeline(preprocessor: ColumnTransformer, estimator) -> Pipeline:
    """Combine a preprocessor and an estimator into a sklearn Pipeline.

    Use this plain sklearn ``Pipeline`` whenever no sampler is
    involved. If a sampler (e.g. SMOTE) is part of the pipeline, build
    an ``imblearn.pipeline.Pipeline`` directly instead, since sklearn
    pipelines do not support samplers.
    """
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def make_imblearn_pipeline(preprocessor: ColumnTransformer, sampler, estimator):
    """Combine preprocessor + sampler + estimator (imbalanced-learn).

    Provided for the modelling layer: samplers only work inside an
    ``imblearn.pipeline.Pipeline``. Imported lazily so the core
    preprocessing module has no hard dependency on imbalanced-learn
    at import time.
    """
    from imblearn.pipeline import Pipeline as ImbPipeline

    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("sampler", sampler),
            ("model", estimator),
        ]
    )
