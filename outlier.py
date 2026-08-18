import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap numerical columns using training-set IQR bounds only."""

    def __init__(self, factor=1.5):
        self.factor = factor
        self.lower_bounds_ = {}
        self.upper_bounds_ = {}

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        lower = q1 - self.factor * iqr
        upper = q3 + self.factor * iqr
        self.lower_bounds_ = {i: float(v) for i, v in enumerate(lower)}
        self.upper_bounds_ = {i: float(v) for i, v in enumerate(upper)}
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        for i in range(X_arr.shape[1]):
            X_arr[:, i] = np.clip(
                X_arr[:, i],
                self.lower_bounds_[i],
                self.upper_bounds_[i],
            )
        return X_arr

    def get_bounds(self, feature_names=None):
        names = feature_names if feature_names is not None else range(self.n_features_in_)
        return {
            str(name): {
                "lower": self.lower_bounds_[i],
                "upper": self.upper_bounds_[i],
            }
            for i, name in enumerate(names)
        }

    def get_outlier_counts(self, X, feature_names=None):
        X_arr = np.asarray(X, dtype=float)
        names = feature_names if feature_names is not None else range(X_arr.shape[1])
        return {
            str(name): int(
                ((X_arr[:, i] < self.lower_bounds_[i]) |
                 (X_arr[:, i] > self.upper_bounds_[i])).sum()
            )
            for i, name in enumerate(names)
        }
