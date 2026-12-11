"""Multivariate environmental similarity surfaces (Elith et al. 2010) (Plan §7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mess(reference: pd.DataFrame, target: pd.DataFrame, features) -> tuple[np.ndarray, np.ndarray]:
    """Return (MESS value, index of the most dissimilar variable) for each target row.
    Negative MESS = at least one variable outside the training range (extrapolation)."""
    R = reference[features].to_numpy(float)
    T = target[features].to_numpy(float)
    sims = np.empty_like(T)
    for j in range(R.shape[1]):
        r = np.sort(R[:, j])
        lo, hi = r[0], r[-1]
        rng = max(hi - lo, 1e-12)
        f = np.searchsorted(r, T[:, j], side="right") / len(r) * 100
        s = np.where(f == 0, (T[:, j] - lo) / rng * 100,
            np.where(f <= 50, 2 * f,
            np.where(f < 100, 2 * (100 - f), (hi - T[:, j]) / rng * 100)))
        sims[:, j] = s
    with np.errstate(invalid="ignore"):
        idx = np.nanargmin(np.where(np.isnan(sims), np.inf, sims), axis=1)
    return sims.min(axis=1), idx
