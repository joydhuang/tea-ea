"""Variety model (var. assamica vs var. sinensis) and plotting helpers for maps (Plan §7).

Variety labels are sparse, so the variety model is a *discriminative* model trained only on
presence records that carry a label: GBIF-labelled varieties plus proxy labels from regions
where one variety dominates (see src/data/clean.py).  It estimates P(assamica | environment)
and is only applied where the species model says tea is suitable.

Caution (see README "Reflections"): most labels are proxies assigned by region, so
the model can learn "where" rather than "what conditions", which inflates its AUC.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from src.config import DATA_PROC
from src.models.spatial_cv import assign_folds


def variety_dataset(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Training rows for the variety model: labelled tea records only. y = 1 for assamica, 0 for sinensis."""
    v = df[(df.y == 1) & df.variety_model.isin(["assamica", "sinensis"]) & (df.split == "train")].copy()
    v["y"] = (v.variety_model == "assamica").astype(int)
    v[["block", "fold"]] = assign_folds(v, n_folds=n_folds, block_deg=1.0, seed=seed).values
    return v.reset_index(drop=True)


_countries = None  # loaded on first use, then reused (a simple cache)


def draw_borders(ax, bbox=None, lw=0.4, color="0.3"):
    """Draw country outlines on a matplotlib axis, only those inside bbox (for speed)."""
    global _countries
    if _countries is None:
        with open(DATA_PROC / "countries.geojson") as f:
            _countries = json.load(f)["features"]
    for feat in _countries:
        geom = feat["geometry"]
        # A country can be one polygon or several (islands); treat both as a list of polygons
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0])  # outer boundary: (lon, lat) pairs
            if bbox is not None:
                # skip outlines entirely outside the box
                if (ring[:, 0].max() < bbox[0] or ring[:, 0].min() > bbox[2] or
                        ring[:, 1].max() < bbox[1] or ring[:, 1].min() > bbox[3]):
                    continue
            ax.plot(ring[:, 0], ring[:, 1], color=color, lw=lw)
    if bbox is not None:
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
    ax.set_aspect("equal")


VARIETY_COLORS = {"neither": "#e8e6e1", "sinensis": "#2a9d8f", "assamica": "#e76f51", "both": "#8a5fbf"}


def variety_raster(res: dict) -> np.ndarray:
    """Turn the per-cell variety labels into a 2-D grid of numbers (0-3) for plotting."""
    codes = {k: i for i, k in enumerate(VARIETY_COLORS)}
    arr = np.full(res["shape"][0] * res["shape"][1], np.nan)
    c = res["cells"]
    arr[c.index.values] = c.variety.map(codes).values
    return arr.reshape(res["shape"])


def variety_cmap():
    """Colour map whose colours line up with the 0-3 codes from variety_raster."""
    return ListedColormap(list(VARIETY_COLORS.values()))
