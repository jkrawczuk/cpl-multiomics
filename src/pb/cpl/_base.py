"""Shared estimator contract and the explicitly normalized CPL objective."""
import numbers
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def normalized_weights(y_pm, mode, sample_weight=None):
    """Custom weights are used as supplied; defaults have total weight one."""
    m = len(y_pm)
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        if weights.ndim == 0:
            weights = np.full(m, float(weights))
        if weights.shape != (m,) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("sample_weight must be finite, nonnegative and match y")
        return weights.copy()
    if mode == "uniform":
        return np.full(m, 1. / m)
    if mode == "balanced":
        return np.where(y_pm > 0, .5 / (y_pm > 0).sum(), .5 / (y_pm < 0).sum())
    raise ValueError("class_weight_mode must be balanced or uniform")


def correlations(X, weighted_dual, chunk_size=4096):
    output = np.empty(X.shape[1])
    for start in range(0, X.shape[1], chunk_size):
        stop = min(start + chunk_size, X.shape[1])
        output[start:stop] = X[:, start:stop].T @ weighted_dual
    return output


class _BaseCPL(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1., class_weight_mode="balanced"):
        self.C = C
        self.class_weight_mode = class_weight_mode

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _prepare_fit(self, X, y, sample_weight):
        # A failed refit must never leave a previously fitted classifier usable.
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if not isinstance(self.C, numbers.Real) or not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be finite and positive")
        if self.class_weight_mode not in ("balanced", "uniform"):
            raise ValueError("class_weight_mode must be balanced or uniform")
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification is supported. CPL requires exactly two classes.")
        yp = np.where(y == self.classes_[1], 1., -1.)
        weights = normalized_weights(yp, self.class_weight_mode, sample_weight)
        return X, yp, weights

    def _finish_fit(self, X, yp, weights, w, b, n_iter):
        self.w_ = np.asarray(w, dtype=float)
        self.b_ = float(b)
        self.coef_ = self.w_.reshape(1, -1)
        self.intercept_ = np.array([self.b_])
        self.sample_weight_ = weights
        self.xi_ = np.maximum(0., 1. - yp * (X @ self.w_ + self.b_))
        self.u_ = np.abs(self.w_)
        self.loss_ = float(weights @ self.xi_)
        self.l1_norm_ = float(self.u_.sum())
        self.l1_norm_raw_ = self.l1_norm_
        self.final_objective_ = (self.loss_, self.l1_norm_)
        self.objective_ = self.l1_norm_ + self.C * self.loss_
        self.n_iter_ = n_iter
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_", "intercept_", "classes_"])
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_[0] + self.intercept_[0]

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]
