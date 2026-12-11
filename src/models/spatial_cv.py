"""Spatial block cross-validation (Plan §4, Phase 3).

Random CV inflates accuracy because neighbouring points are near-duplicates, so
points are grouped into ~100 km grid blocks and whole blocks are assigned to folds.

Refresher: k-fold cross-validation splits the data into k parts ("folds"),
trains on k-1 of them and tests on the one left out, k times. The average test
score estimates how well the model does on data it hasn't seen.
Video: StatQuest, "Machine Learning Fundamentals: Cross Validation"
https://www.youtube.com/watch?v=fSytzGwwBVw

The spatial twist: two tea farms 3 km apart have almost the same climate. If one
is in training and the other in testing, the test is really a memory check. So
we cut the map into 1-degree squares ("blocks", ~100 km) and keep each block
entirely in one fold. Roberts et al. (2017) explain why:
https://doi.org/10.1111/ecog.02881
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_ids(lon, lat, block_deg: float = 1.0) -> np.ndarray:
    """Give every point the ID of the block_deg x block_deg square it falls in."""
    bx = np.floor(np.asarray(lon) / block_deg).astype(int)
    by = np.floor(np.asarray(lat) / block_deg).astype(int)
    return by * 100_000 + bx  # combine (row, col) into one unique integer


def assign_folds(df: pd.DataFrame, n_folds: int = 5, block_deg: float = 1.0,
                 seed: int = 0) -> pd.DataFrame:
    """Greedy balanced assignment of blocks to folds by number of presences and points.

    Blocks hold very different numbers of tea records, so a random assignment
    could give one fold almost all of China. Instead: sort blocks from most to
    fewest presences, and give each block to whichever fold currently has the
    fewest presences (ties: fewest points). This "greedy" rule keeps folds balanced.
    """
    rng = np.random.default_rng(seed)
    b = block_ids(df.lon.values, df.lat.values, block_deg)
    # For each block: n = number of points, p = number of presences (y sums to the count of 1s)
    stats = pd.DataFrame({"b": b, "y": df.y.values}).groupby("b").agg(n=("y", "size"), p=("y", "sum"))
    # shuffle first so blocks with equal counts are ordered randomly
    stats = stats.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    stats = stats.sort_values(["p", "n"], ascending=False, kind="stable")
    load_p, load_n = np.zeros(n_folds), np.zeros(n_folds)  # running totals per fold
    fold_of = {}
    for blk, row in stats.iterrows():
        # lexsort sorts by the LAST key first: lowest presence load, then lowest point load
        k = int(np.lexsort((load_n, load_p))[0])
        fold_of[blk] = k
        load_p[k] += row.p
        load_n[k] += row.n
    return pd.DataFrame({"block": b, "fold": [fold_of[x] for x in b]}, index=df.index)


def iter_folds(folds: np.ndarray):
    """Yield (fold number, training row indices, test row indices) for each fold.

    `yield` makes this a generator: use it in a for-loop, e.g.
        for k, train_idx, test_idx in iter_folds(df.fold.values): ...
    """
    for k in np.unique(folds):
        if k < 0:  # -1 marks holdout rows, which never take part in CV
            continue
        yield k, np.where(folds != k)[0], np.where(folds == k)[0]
