"""Linear classifiers implemented with numpy + scipy.optimize (no scikit-learn).

Interface (:class:`Classifier`): ``fit(X, y)`` with ``y`` in {0 = attack,
1 = bona fide}, ``decision_function(X)`` returning a real-valued score where
HIGHER means MORE LIKELY BONA FIDE. Any model with these two methods (e.g. a
CNN head) can be used by :mod:`fas.pipeline`.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class StandardScaler:
    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_


class Classifier:
    def fit(self, X, y):
        raise NotImplementedError

    def decision_function(self, X):
        raise NotImplementedError

    def predict(self, X, threshold: float = 0.0):
        return (self.decision_function(X) >= threshold).astype(int)


class _LinearModel(Classifier):
    """Shared code: standardisation, optional sqrt (Hellinger) map, class weights."""

    def __init__(self, C: float = 1.0, sqrt_features: bool = True,
                 balanced: bool = True, max_iter: int = 500):
        self.C = C
        self.sqrt_features = sqrt_features
        self.balanced = balanced
        self.max_iter = max_iter

    def _prep(self, X):
        X = np.asarray(X, float)
        if self.sqrt_features:
            X = np.sign(X) * np.sqrt(np.abs(X))  # Hellinger map for histograms
        return X

    def _loss_grad(self, w, X, t, sw):  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        if set(np.unique(y)) - {0, 1} or len(np.unique(y)) < 2:
            raise ValueError("y must contain both classes 0 (attack) and 1 (bona fide)")
        self.scaler_ = StandardScaler().fit(self._prep(X))
        Xs = self.scaler_.transform(self._prep(X))
        Xb = np.hstack([Xs, np.ones((len(Xs), 1))])
        t = 2.0 * y - 1.0
        if self.balanced:
            n = len(y)
            sw = np.where(y == 1, n / (2.0 * (y == 1).sum()), n / (2.0 * (y == 0).sum()))
        else:
            sw = np.ones(len(y))
        w0 = np.zeros(Xb.shape[1])
        res = minimize(self._loss_grad, w0, args=(Xb, t, sw), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x[:-1]
        self.intercept_ = res.x[-1]
        self.converged_ = bool(res.success)
        return self

    def decision_function(self, X):
        return self.scaler_.transform(self._prep(X)) @ self.coef_ + self.intercept_

    @staticmethod
    def _reg(w):
        wr = w.copy()
        wr[-1] = 0.0  # do not penalise the bias
        return 0.5 * wr @ wr, wr


class LogisticRegression(_LinearModel):
    """L2-regularised logistic regression: 0.5||w||^2 + C * sum_i s_i log(1+exp(-t_i w.x_i))."""

    def _loss_grad(self, w, X, t, sw):
        z = t * (X @ w)
        loss = np.sum(sw * np.logaddexp(0.0, -z))
        sig = 0.5 * (1.0 + np.tanh(-0.5 * z))  # = 1/(1+exp(z)), numerically safe
        grad = -X.T @ (sw * t * sig)
        r, wr = self._reg(w)
        return r + self.C * loss, wr + self.C * grad


class LinearSVM(_LinearModel):
    """L2-regularised linear SVM with squared hinge loss (like LIBLINEAR's L2-loss SVC)."""

    def _loss_grad(self, w, X, t, sw):
        margin = 1.0 - t * (X @ w)
        act = np.clip(margin, 0, None)
        loss = np.sum(sw * act ** 2)
        grad = -2.0 * X.T @ (sw * t * act)
        r, wr = self._reg(w)
        return r + self.C * loss, wr + self.C * grad


MODELS = {"logreg": LogisticRegression, "svm": LinearSVM}


def build_classifier(name: str = "svm", **kw) -> Classifier:
    try:
        return MODELS[name](**kw)
    except KeyError:
        raise ValueError(f"unknown classifier {name!r}; choose from {sorted(MODELS)}") from None
