"""Pseudo-absence (background) sampling and the modelling table (Plan §4.2, Phase 3).

The key problem: GBIF tells us where tea *is*, but nobody records where tea
*isn't*. A classifier needs both classes. The standard fix in species
distribution modelling is "background" (pseudo-absence) points: random
locations that stand in for "not known to have tea". The model then learns how
tea places differ from the surrounding landscape.

Where we draw background points matters a lot (Barbet-Massin et al. 2012,
https://doi.org/10.1111/j.2041-210X.2011.00172.x). Too far away and the model
only learns "land vs desert", which is easy and useless.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import DATA_PROC, HOLDOUT_COUNTRIES, RANDOM_STATE
from src.data import boundaries, grid
from src.features.engineer import RASTER_LAYERS
from src.features.extract import extract
from src.models.spatial_cv import assign_folds

R_EARTH = 6371.0


def sample_background(occ: pd.DataFrame, ratio: float = 5.0, min_km: float = 10.0,
                      max_km: float = 300.0, min_per_country: int = 50,
                      seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Background points in the same countries as the presences, at `ratio` x presences per
    country, > min_km from any presence (so they are not near-duplicates of presences) and
    < max_km from one (keeps them in the same broad ecoregions; avoids a trivial
    'ocean/desert vs land' model)."""
    rng = np.random.default_rng(seed)
    ct = boundaries.code_table().set_index("iso2")
    country = grid.read("country")
    # Only sample cells that have data for the key layers
    valid = np.ones_like(country, dtype=bool)
    for name in ("bio1", "bio12", "soil_ph", "elev"):
        valid &= ~np.isnan(grid.read(name))
    # A BallTree finds "nearest presence" for thousands of cells quickly.
    # metric="haversine" means distances on a sphere (inputs must be in radians).
    tree = BallTree(np.radians(occ[["lat", "lon"]].values), metric="haversine")

    parts = []
    for iso, n_pres in occ.country.value_counts().items():  # one country at a time
        if iso not in ct.index:
            continue
        rows, cols = np.nonzero((country == ct.loc[iso, "code"]) & valid)  # this country's cells
        if len(rows) == 0:
            continue
        lon, lat = grid.cell_center(rows, cols)
        d, _ = tree.query(np.radians(np.c_[lat, lon]), k=1)  # distance to nearest presence
        d = d[:, 0] * R_EARTH                                # radians -> km
        ok = (d > min_km) & (d < max_km)                     # the 10-300 km "ring"
        lon, lat = lon[ok], lat[ok]
        # ratio x presences, but at least min_per_country and never more cells than exist
        n = int(min(len(lon), max(min_per_country, round(ratio * n_pres))))
        if n == 0:
            continue
        idx = rng.choice(len(lon), size=n, replace=False)
        parts.append(pd.DataFrame({"lon": lon[idx], "lat": lat[idx], "country": iso}))
    bg = pd.concat(parts, ignore_index=True)
    # jitter within the cell so points are not on cell centres
    half = grid.GRID_RES / 2
    bg["lon"] += rng.uniform(-half, half, len(bg)) * 0.9
    bg["lat"] += rng.uniform(-half, half, len(bg)) * 0.9
    return bg


def build_dataset(occ: pd.DataFrame, ratio: float = 5.0, n_folds: int = 5,
                  block_deg: float = 1.0, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Build the one table every model trains on.

    Columns: lon, lat, country, y (1 = tea record, 0 = background), the 33 features,
    split ("train" or East-Africa "holdout"), and fold (which cross-validation
    fold a training row belongs to; -1 for holdout rows).
    """
    bg = sample_background(occ, ratio=ratio, seed=seed)
    pres = occ[["lon", "lat", "country", "variety_model", "variety_source"]].assign(y=1)
    bg = bg.assign(y=0, variety_model=None, variety_source="none")
    df = pd.concat([pres, bg], ignore_index=True)  # stack presences on top of background
    X = extract(df.lon.values, df.lat.values)
    df = pd.concat([df.reset_index(drop=True), X], axis=1)  # glue feature columns alongside
    df = df[df[RASTER_LAYERS].notna().all(axis=1)].reset_index(drop=True)
    df["split"] = np.where(df.country.isin(HOLDOUT_COUNTRIES), "holdout", "train")
    df["fold"] = -1
    tr = df.split == "train"
    # Spatial folds (see src/models/spatial_cv.py) only for training rows
    df.loc[tr, ["block", "fold"]] = assign_folds(df.loc[tr], n_folds=n_folds, block_deg=block_deg,
                                                 seed=seed).values
    df["fold"] = df["fold"].astype(int)
    return df


def build(force: bool = False, ratio: float = 5.0):
    """Build once and save data/processed/dataset.parquet; reload it afterwards."""
    out = DATA_PROC / "dataset.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    occ = pd.read_parquet(DATA_PROC / "occurrences.parquet")
    df = build_dataset(occ, ratio=ratio)
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    d = build(force=True)
    print(d.groupby(["split", "y"]).size())
