"""Multivariate environmental similarity surfaces (Elith et al. 2010) (Plan §7).

A model can only be trusted under conditions it has seen. If a candidate region
is hotter than anywhere in the training data, the prediction there is
*extrapolation*: a guess. MESS flags those cells so the maps can say
"suitable, AND the model has seen conditions like this".

Paper: Elith, Kearney & Phillips (2010), https://doi.org/10.1111/j.2041-210X.2010.00036.x
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mess(reference: pd.DataFrame, target: pd.DataFrame, features) -> tuple[np.ndarray, np.ndarray]:
    """Return (MESS value, index of the most dissimilar variable) for each target row.
    Negative MESS = at least one variable outside the training range (extrapolation).

    For each variable, a target value gets a similarity score:
    - inside the training range: based on its percentile f; highest (100) at the median,
      falling to 0 at the min and max;
    - outside the range: negative, by how far outside it is (as % of the range).
    A cell's MESS is its *worst* variable's score, so one out-of-range variable is enough.
    """
    R = reference[features].to_numpy(float)
    T = target[features].to_numpy(float)
    sims = np.empty_like(T)
    for j in range(R.shape[1]):  # one variable at a time
        r = np.sort(R[:, j])
        lo, hi = r[0], r[-1]
        rng = max(hi - lo, 1e-12)
        # f = percentile of each target value within the training values (0-100)
        f = np.searchsorted(r, T[:, j], side="right") / len(r) * 100
        # nested np.where = "if f == 0 ... elif f <= 50 ... elif f < 100 ... else ..."
        s = np.where(f == 0, (T[:, j] - lo) / rng * 100,
            np.where(f <= 50, 2 * f,
            np.where(f < 100, 2 * (100 - f), (hi - T[:, j]) / rng * 100)))
        sims[:, j] = s
    with np.errstate(invalid="ignore"):
        idx = np.nanargmin(np.where(np.isnan(sims), np.inf, sims), axis=1)  # which variable is worst
    return sims.min(axis=1), idx
