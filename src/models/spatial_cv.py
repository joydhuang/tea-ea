"""Spatial block cross-validation (Plan §4, Phase 3).

Random CV inflates accuracy because neighbouring points are near-duplicates, so
points are grouped into ~100 km grid blocks and whole blocks are assigned to folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_ids(lon, lat, block_deg: float = 1.0) -> np.ndarray:
    bx = np.floor(np.asarray(lon) / block_deg).astype(int)
    by = np.floor(np.asarray(lat) / block_deg).astype(int)
    return by * 100_000 + bx


def assign_folds(df: pd.DataFrame, n_folds: int = 5, block_deg: float = 1.0,
                 seed: int = 0) -> pd.DataFrame:
    """Greedy balanced assignment of blocks to folds by number of presences and points."""
    rng = np.random.default_rng(seed)
    b = block_ids(df.lon.values, df.lat.values, block_deg)
    stats = pd.DataFrame({"b": b, "y": df.y.values}).groupby("b").agg(n=("y", "size"), p=("y", "sum"))
    stats = stats.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    stats = stats.sort_values(["p", "n"], ascending=False, kind="stable")
    load_p, load_n = np.zeros(n_folds), np.zeros(n_folds)
    fold_of = {}
    for blk, row in stats.iterrows():
        k = int(np.lexsort((load_n, load_p))[0])
        fold_of[blk] = k
        load_p[k] += row.p
        load_n[k] += row.n
    return pd.DataFrame({"block": b, "fold": [fold_of[x] for x in b]}, index=df.index)


def iter_folds(folds: np.ndarray):
    for k in np.unique(folds):
        if k < 0:
            continue
        yield k, np.where(folds != k)[0], np.where(folds == k)[0]
