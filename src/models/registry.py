"""Learner decoders: map normalized hyperparameter genes in [0,1] to scikit-learn models
(Plan §5.1).  Every learner reads the first few of N_HP genes it needs."""
from __future__ import annotations

import warnings

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

import inspect

_LR_PARAMS = inspect.signature(LogisticRegression).parameters


def l1_logreg(C: float, **kw):
    """L1 logistic regression across scikit-learn versions (>=1.10 uses alpha/l1_ratio)."""
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(alpha=1.0 / C, l1_ratio=1.0, solver="newton-cd", **kw)
    if "penalty" not in _LR_PARAMS:
        return LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", **kw)
    return LogisticRegression(penalty="l1", C=C, solver="liblinear", **kw)

N_HP = 4
LEARNERS = ["logreg_l1", "random_forest", "lightgbm", "svm_rbf", "mlp", "maxent_glm"]
SVM_MAX_TRAIN = 3000  # SVC is O(n^2): subsample its training rows


def _log(g, lo, hi):
    return float(10 ** (lo + (hi - lo) * g))


def _int(g, lo, hi):
    return int(round(lo + (hi - lo) * g))


def decode(learner: int, hp) -> dict:
    """Human-readable hyperparameters for a learner from genes hp (len N_HP, in [0,1])."""
    g = np.clip(np.asarray(hp, float), 0, 1)
    name = LEARNERS[learner]
    if name == "logreg_l1":
        return {"C": _log(g[0], -3, 2)}
    if name == "random_forest":
        depth = _int(g[1], 2, 31)
        return {"n_estimators": _int(g[0], 50, 400), "max_depth": None if depth > 30 else depth,
                "min_samples_leaf": _int(g[2], 1, 20), "max_features": round(0.1 + 0.9 * g[3], 2)}
    if name == "lightgbm":
        return {"learning_rate": _log(g[0], -2.3, -0.7), "max_depth": _int(g[1], 2, 12),
                "subsample": round(0.5 + 0.5 * g[2], 2), "reg_lambda": _log(g[3], -3, 2)}
    if name == "svm_rbf":
        return {"C": _log(g[0], -2, 3), "gamma": _log(g[1], -4, 0.5)}
    if name == "mlp":
        layers = _int(g[0], 1, 3)
        width = _int(g[1], 8, 128)
        return {"hidden_layer_sizes": tuple([width] * layers), "alpha": _log(g[2], -5, 0),
                "learning_rate_init": _log(g[3], -4, -2)}
    if name == "maxent_glm":
        return {"C": _log(g[0], -3, 1), "products": bool(g[1] > 0.5)}
    raise ValueError(name)


def build(learner: int, hp, seed: int = 0, n_jobs: int = 1):
    name = LEARNERS[learner]
    p = decode(learner, hp)
    if name == "logreg_l1":
        return make_pipeline(StandardScaler(), l1_logreg(
            p["C"], class_weight="balanced", max_iter=500))
    if name == "random_forest":
        return RandomForestClassifier(**p, class_weight="balanced_subsample", n_jobs=n_jobs,
                                      random_state=seed)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=300, num_leaves=2 ** min(p["max_depth"], 8) - 1,
                              subsample_freq=1, class_weight="balanced", random_state=seed,
                              n_jobs=n_jobs, verbose=-1, **p)
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=p["C"], gamma=p["gamma"], class_weight="balanced",
                                                   cache_size=500))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(**p, max_iter=300, early_stopping=True,
                                                             random_state=seed))
    if name == "maxent_glm":
        # MaxEnt-style: linear + quadratic (+ product) features with an L1 penalty
        poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False) if p["products"] \
            else _Quadratic()
        return make_pipeline(StandardScaler(), poly, StandardScaler(), l1_logreg(
            p["C"], class_weight="balanced", max_iter=500))
    raise ValueError(name)


class _Quadratic:
    """Linear + squared terms (MaxEnt 'LQ' feature classes)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.hstack([X, X ** 2])

    def fit_transform(self, X, y=None):
        return self.transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **kw):
        return self


def fit(model, X, y, learner: int, seed: int = 0):
    if LEARNERS[learner] == "svm_rbf" and len(y) > SVM_MAX_TRAIN:
        rng = np.random.default_rng(seed)
        idx = _stratified_subsample(y, SVM_MAX_TRAIN, rng)
        X, y = X[idx], y[idx]
    model.fit(X, y)
    return model


def _stratified_subsample(y, n, rng):
    idx = []
    for cls in np.unique(y):
        ix = np.where(y == cls)[0]
        k = max(1, int(round(n * len(ix) / len(y))))
        idx.append(rng.choice(ix, size=min(k, len(ix)), replace=False))
    return np.concatenate(idx)


def score(model, X) -> np.ndarray:
    """Continuous suitability score (probability when available)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    s = model.decision_function(X)
    return 1 / (1 + np.exp(-s))
