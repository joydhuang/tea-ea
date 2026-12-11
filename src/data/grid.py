"""Helpers for the common 5' global grid that every raster layer is aligned to."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import from_bounds, Window

from src.config import GRID_HEIGHT, GRID_RES, GRID_TRANSFORM, GRID_WIDTH, RASTER_DIR

TRANSFORM = Affine(*GRID_TRANSFORM)
CRS = "EPSG:4326"


def path(name: str):
    return RASTER_DIR / f"{name}.tif"


def write(name: str, arr: np.ndarray, dtype="float32", nodata=np.nan):
    assert arr.shape == (GRID_HEIGHT, GRID_WIDTH), arr.shape
    prof = dict(driver="GTiff", height=GRID_HEIGHT, width=GRID_WIDTH, count=1, dtype=dtype,
                crs=CRS, transform=TRANSFORM, nodata=nodata, compress="deflate",
                tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path(name), "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)


def exists(name: str) -> bool:
    return path(name).exists()


def window_for(bbox) -> Window:
    lon0, lat0, lon1, lat1 = bbox
    w = from_bounds(lon0, lat0, lon1, lat1, TRANSFORM).round_offsets().round_lengths()
    return w


def read(name: str, bbox=None) -> np.ndarray:
    with rasterio.open(path(name)) as src:
        if bbox is None:
            a = src.read(1)
        else:
            a = src.read(1, window=window_for(bbox))
    if a.dtype.kind == "f":
        a = a.astype("float32")
    return a


def window_coords(bbox):
    """Cell-centre lon/lat 2-D arrays for a bbox window."""
    w = window_for(bbox)
    rows = np.arange(w.row_off, w.row_off + w.height)
    cols = np.arange(w.col_off, w.col_off + w.width)
    lon = -180 + (cols + 0.5) * GRID_RES
    lat = 90 - (rows + 0.5) * GRID_RES
    return np.meshgrid(lon, lat)


def rowcol(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    col = np.floor((lon + 180) / GRID_RES).astype(int).clip(0, GRID_WIDTH - 1)
    row = np.floor((90 - lat) / GRID_RES).astype(int).clip(0, GRID_HEIGHT - 1)
    return row, col


def cell_center(row, col):
    return -180 + (np.asarray(col) + 0.5) * GRID_RES, 90 - (np.asarray(row) + 0.5) * GRID_RES


def sample(name: str, lon, lat) -> np.ndarray:
    """Value of a full global layer at points (reads the whole layer once)."""
    a = read(name)
    r, c = rowcol(lon, lat)
    return a[r, c]


def cell_area_km(lat):
    """Approximate width/height of a grid cell (km) at a latitude."""
    h = GRID_RES * 111.32
    w = GRID_RES * 111.32 * np.cos(np.deg2rad(lat))
    return w, h
