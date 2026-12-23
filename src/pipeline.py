"""Preprocessing and model pipeline builders for the Flight Delay Early Alert project.

Design rules (Phase 4 decisions):
- All learned transforms live inside a scikit-learn Pipeline/ColumnTransformer.
- Fit on training data only (enforced by Pipeline usage in CV/notebook).
- OneHotEncoder(handle_unknown="ignore", min_frequency=0.001) for categoricals.
- Scaling is applied only when the model needs it (Logistic Regression).
- No resampling inside the pipeline in Phase 4 (imbalance handled via class_weight later).
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip one numeric column at a training-set quantile (learned in fit).

    Used only in the Phase 4 diagnostic for scheduled block time. It would only join the
    final pipeline if the team approves capping; the quantile is learned on training rows.
    """

    def __init__(self, column: str, quantile: float = 0.99):
        self.column = column
        self.quantile = quantile

    def fit(self, X, y=None):
        self.upper_ = X[self.column].quantile(self.quantile)
        return self

    def transform(self, X):
        out = X.copy()
        out[self.column] = out[self.column].clip(upper=self.upper_)
        return out


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    scale_numeric: bool = False,
    min_frequency: int | float | None = 0.001,
) -> ColumnTransformer:
    """Build a ColumnTransformer for the given feature lists.

    Numeric: median imputation (+ optional StandardScaler for linear models).
    Categorical: most_frequent imputation + OneHotEncoder(handle_unknown='ignore').

    min_frequency=0.001 merges airports and routes that appear in fewer than 0.1% of
    training rows into an 'infrequent' bucket (Phase 4 evidence: the 628 origin airports
    and 629 destination airports collapse to a few hundred stable indicators).
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_model_pipeline(
    estimator,
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    scale_numeric: bool = False,
    min_frequency: int | float | None = 0.001,
) -> Pipeline:
    """Wrap preprocessing + estimator into a single sklearn Pipeline."""
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=scale_numeric,
        min_frequency=min_frequency,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
