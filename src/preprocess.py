"""Preprocessing that learns from data. Fit on the training split only."""
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def make_preprocessor():
    """median imputation (+ missing indicators) -> log1p -> drop constant -> standardise.

    Learned on train: the medians, which columns get an indicator, which
    columns are constant, the means and standard deviations.
    Not learned: log1p (a fixed function).
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("drop_constant", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
    ])


def transform_in_chunks(pipe, X, chunk=500_000):
    """pipe.transform on large arrays without holding several float copies at once."""
    out = None
    for start in range(0, len(X), chunk):
        part = pipe.transform(X[start:start + chunk]).astype(np.float32, copy=False)
        if out is None:
            out = np.empty((len(X), part.shape[1]), dtype=np.float32)
        out[start:start + chunk] = part
    return out
