"""SHAP values and grouped permutation importance for the chosen model (Plan §6.2-6.3).

Two ways to ask "what does the model rely on?":

1. SHAP (SHapley Additive exPlanations) splits each single prediction into
   contributions from each feature: "this location scores 0.8, and soil pH
   added +0.2, rainfall added +0.1, ...". It comes from Shapley values in game
   theory (how to share a payout fairly among players).
   Docs + intro: https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html
   Book chapter: Molnar, "Interpretable Machine Learning", ch. on SHAP
   https://christophm.github.io/interpretable-ml-book/shap.html

2. Permutation importance: shuffle one column so it becomes random noise and see
   how much AUC drops. A big drop = the model needed that information. We also
   shuffle whole *groups* (all soil columns together), because correlated
   features can cover for each other when shuffled one at a time.
   https://scikit-learn.org/stable/modules/permutation_importance.html
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.features.engineer import GROUP_OF
from src.models.final import FittedModel

# Tree models have a fast, exact SHAP algorithm (TreeExplainer); others use a slower approximation.
TREE_LEARNERS = {"random_forest", "lightgbm"}


def shap_values(fm: FittedModel, df: pd.DataFrame, n_background: int = 200, n_explain: int = 1000,
                seed: int = 0) -> pd.DataFrame:
    """SHAP values (on the probability/score scale) for up to n_explain rows of df.

    Returns a table the same shape as the explained rows: one SHAP value per row and feature.
    The "background" rows define the baseline: SHAP explains how each row differs from them.
    """
    rng = np.random.default_rng(seed)
    X = df[fm.features].astype(np.float32)
    # Explaining every row is slow, so take a random sample
    Xe = X.iloc[rng.choice(len(X), min(n_explain, len(X)), replace=False)] if len(X) > n_explain else X
    bg = X.iloc[rng.choice(len(X), min(n_background, len(X)), replace=False)]
    if fm.learner in TREE_LEARNERS:
        ex = shap.TreeExplainer(fm.model, data=bg.values, model_output="probability",
                                feature_perturbation="interventional")
        sv = ex.shap_values(Xe.values, check_additivity=False)
        # Different shap versions return class-1 values in different shapes; normalise to (rows, features)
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
    """SHAP values for specific rows (used for limiting-factor maps).

    For a map cell scored "unsuitable", the feature with the most negative SHAP
    value is the one pulling the score down hardest: its *limiting factor*.
    """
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
    """Mean |SHAP| per feature: how much each feature moves predictions on average (either direction)."""
    return sv.abs().mean().sort_values(ascending=False)


def grouped_permutation_importance(fm: FittedModel, df: pd.DataFrame, y, groups=None,
                                   n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop in AUC when all features of a group (soil, temperature, precipitation, topography)
    are permuted together, and per single feature.

    Each shuffle is repeated n_repeats times because one random shuffle can be lucky;
    we report the mean drop and its standard deviation.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    X = df[fm.features].to_numpy(np.float32)
    base = roc_auc_score(y, fm.predict_array(X))  # AUC with nothing shuffled
    groups = groups or {}
    if not groups:  # default: group the model's features using engineer.GROUP_OF
        for f in fm.features:
            groups.setdefault(GROUP_OF.get(f, "other"), []).append(f)
    rows = []
    units = [("group", g, fs) for g, fs in groups.items()] + [("feature", f, [f]) for f in fm.features]
    for kind, name, fs in units:
        idx = [fm.features.index(f) for f in fs if f in fm.features]  # column numbers to shuffle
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
