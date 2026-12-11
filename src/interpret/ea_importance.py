"""EA-derived importance: how often each feature survives selection in good models (Plan §6.1).

A free by-product of the EA: it has tried thousands of feature subsets. If a
feature is switched on in almost every good model, the search "voted" for it.
This is a different lens from SHAP (which explains one fitted model), so we
compare the two in notebook 04.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def selection_frequency(genomes, feature_names) -> pd.Series:
    """Fraction of genomes (e.g. a Pareto set pooled over seeds) that keep each feature.

    Stack the masks into a matrix (rows = genomes, columns = features); the column
    means are the share of genomes using each feature (True counts as 1).
    """
    M = np.array([np.asarray(g["mask"] if isinstance(g, dict) else g.mask, bool) for g in genomes])
    return pd.Series(M.mean(0), index=feature_names).sort_values(ascending=False)


def top_models_frequency(history: pd.DataFrame, feature_names, auc_within: float = 0.01) -> pd.Series:
    """Frequency among all evaluated models whose AUC is within `auc_within` of the best."""
    good = history[history.auc >= history.auc.max() - auc_within]
    return selection_frequency(good.genome.tolist(), feature_names)
