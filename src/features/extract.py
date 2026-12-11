"""Extract raster predictors at points (Plan §4, Phase 2).

Two ways to turn map layers into a table the model can read:
- extract():      one row per *point* (e.g. each tea record), for training.
- stack_window(): one row per *grid cell* in a box, for drawing prediction maps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import grid
from src.features.engineer import RASTER_LAYERS, add_derived


def extract(lon, lat, layers=RASTER_LAYERS) -> pd.DataFrame:
    """Look up every layer's value at each (lon, lat) point; one row per point."""
    r, c = grid.rowcol(lon, lat)
    out = {}
    for name in layers:
        out[name] = grid.read(name)[r, c]
    return add_derived(pd.DataFrame(out))  # add ph_dev5 and rain_deficit


def stack_window(bbox, layers=RASTER_LAYERS):
    """All layers for a bbox as a (n_cells, n_features) frame + lon/lat + 2-D shape.

    .ravel() flattens a 2-D map into a 1-D column. We return the original 2-D
    shape so predictions can be reshaped back into a map afterwards.
    """
    lon, lat = grid.window_coords(bbox)
    cols = {name: grid.read(name, bbox).ravel() for name in layers}
    df = add_derived(pd.DataFrame(cols))
    df["lon"], df["lat"] = lon.ravel(), lat.ravel()
    df["country_code"] = grid.read("country", bbox).ravel()
    return df, lon.shape


def valid_mask(df: pd.DataFrame, layers=RASTER_LAYERS) -> np.ndarray:
    """True for rows with no missing values (i.e. land cells with complete data)."""
    return df[list(layers)].notna().all(axis=1).values
