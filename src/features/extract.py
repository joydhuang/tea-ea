"""Extract raster predictors at points (Plan §4, Phase 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import grid
from src.features.engineer import RASTER_LAYERS, add_derived


def extract(lon, lat, layers=RASTER_LAYERS) -> pd.DataFrame:
    r, c = grid.rowcol(lon, lat)
    out = {}
    for name in layers:
        out[name] = grid.read(name)[r, c]
    return add_derived(pd.DataFrame(out))


def stack_window(bbox, layers=RASTER_LAYERS):
    """All layers for a bbox as a (n_cells, n_features) frame + lon/lat + 2-D shape."""
    lon, lat = grid.window_coords(bbox)
    cols = {name: grid.read(name, bbox).ravel() for name in layers}
    df = add_derived(pd.DataFrame(cols))
    df["lon"], df["lat"] = lon.ravel(), lat.ravel()
    df["country_code"] = grid.read("country", bbox).ravel()
    return df, lon.shape


def valid_mask(df: pd.DataFrame, layers=RASTER_LAYERS) -> np.ndarray:
    return df[list(layers)].notna().all(axis=1).values
