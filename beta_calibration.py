import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from betacal import BetaCalibration

_EPS = 1e-6


class BetaCalibratedXGB(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator, fold_indices):
        self.estimator = estimator
        self.fold_indices = fold_indices

    def fit(self, X, y):
        X_arr = X.values if hasattr(X, "iloc") else np.asarray(X)
        y_arr = np.asarray(y)
        n = len(y_arr)

        oof_raw_p = np.full(n, np.nan)
        for train_idx, val_idx in self.fold_indices:
            fold_model = clone(self.estimator)
            fold_model.fit(X_arr[train_idx], y_arr[train_idx])
            oof_raw_p[val_idx] = fold_model.predict_proba(X_arr[val_idx])[:, 1]

        missing = np.isnan(oof_raw_p)
        if missing.any():
            fallback_model = clone(self.estimator)
            fallback_model.fit(X_arr, y_arr)
            oof_raw_p[missing] = fallback_model.predict_proba(X_arr[missing])[:, 1]

        oof_raw_p = np.clip(oof_raw_p, _EPS, 1 - _EPS)
        self.calibrator_ = BetaCalibration(parameters="abm")
        self.calibrator_.fit(oof_raw_p, y_arr)

        self.base_estimator_ = clone(self.estimator)
        self.base_estimator_.fit(X_arr, y_arr)
        self.classes_ = self.base_estimator_.classes_
        return self

    def predict_proba(self, X):
        X_arr = X.values if hasattr(X, "iloc") else np.asarray(X)
        raw_p = self.base_estimator_.predict_proba(X_arr)[:, 1]
        raw_p = np.clip(raw_p, _EPS, 1 - _EPS)
        calibrated_p = self.calibrator_.predict(raw_p)
        return np.column_stack([1 - calibrated_p, calibrated_p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)