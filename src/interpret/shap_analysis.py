"""SHAP values and grouped permutation importance for the chosen model (Plan §6.2-6.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.features.engineer import GROUP_OF
from src.models.final import FittedModel

TREE_LEARNERS = {"random_forest", "lightgbm"}


def shap_values(fm: FittedModel, df: pd.DataFrame, n_background: int = 200, n_explain: int = 1000,
                seed: int = 0) -> pd.DataFrame:
    """SHAP values (on the probability/score scale) for up to n_explain rows of df."""
    rng = np.random.default_rng(seed)
    X = df[fm.features].astype(np.float32)
    Xe = X.iloc[rng.choice(len(X), min(n_explain, len(X)), replace=False)] if len(X) > n_explain else X
    bg = X.iloc[rng.choice(len(X), min(n_background, len(X)), replace=False)]
    if fm.learner in TREE_LEARNERS:
        ex = shap.TreeExplainer(fm.model, data=bg.values, model_output="probability",
                                feature_perturbation="interventional")
        sv = ex.shap_values(Xe.values, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
    else:
        f = lambda A: fm.predict_array(A)
        ex = shap.explainers.Permutation(f, shap.maskers.Independent(bg.values, max_samples=100))
        sv = ex(Xe.values, max_evals=2 * len(fm.features) + 1).values
    out = pd.DataFrame(sv, columns=fm.features, index=Xe.index)
    return out


def shap_for_rows(fm: FittedModel, X: pd.DataFrame, background: pd.DataFrame, seed: int = 0):
    """SHAP values for specific rows (used for limiting-factor maps)."""
    bg = background[fm.features].sample(min(150, len(background)), random_state=seed).values.astype(np.float32)
    Xv = X[fm.features].values.astype(np.float32)
    if fm.learner in TREE_LEARNERS:
        ex = shap.TreeExplainer(fm.model, data=bg, model_output="probability",
                                feature_perturbation="interventional")
        sv = ex.shap_values(Xv, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
    else:
        ex = shap.explainers.Permutation(fm.predict_array, shap.maskers.Independent(bg, max_samples=100))
        sv = ex(Xv, max_evals=2 * len(fm.features) + 1).values
    return pd.DataFrame(sv, columns=fm.features, index=X.index)


def global_importance(sv: pd.DataFrame) -> pd.Series:
    return sv.abs().mean().sort_values(ascending=False)


def grouped_permutation_importance(fm: FittedModel, df: pd.DataFrame, y, groups=None,
                                   n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop in AUC when all features of a group (soil, temperature, precipitation, topography)
    are permuted together, and per single feature."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    X = df[fm.features].to_numpy(np.float32)
    base = roc_auc_score(y, fm.predict_array(X))
    groups = groups or {}
    if not groups:
        for f in fm.features:
            groups.setdefault(GROUP_OF.get(f, "other"), []).append(f)
    rows = []
    units = [("group", g, fs) for g, fs in groups.items()] + [("feature", f, [f]) for f in fm.features]
    for kind, name, fs in units:
        idx = [fm.features.index(f) for f in fs if f in fm.features]
        if not idx:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, idx] = X[perm][:, idx]     # permute the group jointly
            drops.append(base - roc_auc_score(y, fm.predict_array(Xp)))
        rows.append({"kind": kind, "name": name, "auc_drop": np.mean(drops), "sd": np.std(drops),
                     "n_features": len(idx)})
    return pd.DataFrame(rows).sort_values(["kind", "auc_drop"], ascending=[True, False])
