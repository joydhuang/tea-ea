"""Helpers for the common 5' global grid that every raster layer is aligned to.

Think of each layer (temperature, rainfall, soil pH, ...) as a 2160 x 4320
spreadsheet of numbers covering the world. These functions save and load those
layers as GeoTIFF files, and convert between (longitude, latitude) and
(row, column) so we can look up "what is the soil pH at this tea farm?".

Packages: numpy (arrays) and rasterio (reading/writing GeoTIFFs).
Rasterio quick start: https://rasterio.readthedocs.io/en/stable/quickstart.html
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import from_bounds, Window

from src.config import GRID_HEIGHT, GRID_RES, GRID_TRANSFORM, GRID_WIDTH, RASTER_DIR

TRANSFORM = Affine(*GRID_TRANSFORM)  # (row, col) <-> (lon, lat), see config.py
CRS = "EPSG:4326"  # "plain" longitude/latitude in degrees (the GPS coordinate system)


def path(name: str):
    """File where the layer called `name` is stored, e.g. rasters/bio1.tif."""
    return RASTER_DIR / f"{name}.tif"


def write(name: str, arr: np.ndarray, dtype="float32", nodata=np.nan):
    """Save a full-world 2-D array as a GeoTIFF on our grid.

    `nodata` marks cells with no value (ocean, missing data). We use NaN
    ("not a number") so numpy calculations skip them naturally.
    """
    # Guard: refuse to save a layer that isn't on our exact grid.
    assert arr.shape == (GRID_HEIGHT, GRID_WIDTH), arr.shape
    # The "profile" is the GeoTIFF's metadata: size, data type, where on Earth it is,
    # plus compression and tiling so the files stay small and fast to read.
    prof = dict(driver="GTiff", height=GRID_HEIGHT, width=GRID_WIDTH, count=1, dtype=dtype,
                crs=CRS, transform=TRANSFORM, nodata=nodata, compress="deflate",
                tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path(name), "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)  # band 1 (each of our files has a single band)


def exists(name: str) -> bool:
    """Has this layer already been built? Lets us skip slow steps on reruns."""
    return path(name).exists()


def window_for(bbox) -> Window:
    """Translate a lon/lat box into the block of rows/columns that covers it."""
    lon0, lat0, lon1, lat1 = bbox
    w = from_bounds(lon0, lat0, lon1, lat1, TRANSFORM).round_offsets().round_lengths()
    return w


def read(name: str, bbox=None) -> np.ndarray:
    """Load a layer: the whole world, or only the part inside `bbox` (faster for maps)."""
    with rasterio.open(path(name)) as src:
        if bbox is None:
            a = src.read(1)
        else:
            a = src.read(1, window=window_for(bbox))
    if a.dtype.kind == "f":  # floating-point layer -> use 32-bit floats to save memory
        a = a.astype("float32")
    return a


def window_coords(bbox):
    """Cell-centre lon/lat 2-D arrays for a bbox window.

    Returns two arrays the same shape as `read(name, bbox)`: the longitude and
    latitude of the centre of every cell. Handy for plotting.
    """
    w = window_for(bbox)
    rows = np.arange(w.row_off, w.row_off + w.height)
    cols = np.arange(w.col_off, w.col_off + w.width)
    lon = -180 + (cols + 0.5) * GRID_RES  # +0.5 = middle of the cell, not its corner
    lat = 90 - (rows + 0.5) * GRID_RES
    return np.meshgrid(lon, lat)


def rowcol(lon, lat):
    """Which grid cell (row, col) contains each point? Works on whole arrays at once."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    # Divide the distance from the map's left/top edge by the cell size and round down.
    # .clip keeps points on the very edge (lon = 180) inside the grid.
    col = np.floor((lon + 180) / GRID_RES).astype(int).clip(0, GRID_WIDTH - 1)
    row = np.floor((90 - lat) / GRID_RES).astype(int).clip(0, GRID_HEIGHT - 1)
    return row, col


def cell_center(row, col):
    """The opposite of rowcol: the lon/lat at the centre of a cell."""
    return -180 + (np.asarray(col) + 0.5) * GRID_RES, 90 - (np.asarray(row) + 0.5) * GRID_RES


def sample(name: str, lon, lat) -> np.ndarray:
    """Value of a full global layer at points (reads the whole layer once)."""
    a = read(name)
    r, c = rowcol(lon, lat)
    return a[r, c]  # numpy "fancy indexing": one value per (row, col) pair


def cell_area_km(lat):
    """Approximate width/height of a grid cell (km) at a latitude.

    One degree of latitude is always ~111.32 km. One degree of longitude shrinks
    toward the poles by cos(latitude), so cells get narrower as you go north/south.
    """
    h = GRID_RES * 111.32
    w = GRID_RES * 111.32 * np.cos(np.deg2rad(lat))
    return w, h
