"""WorldClim 2.1 bioclim, monthly Tmin and elevation at 5' (Plan §3, Phase 1).

WorldClim (https://www.worldclim.org) provides global climate maps averaged over
1970-2000. The 19 "bioclimatic variables" (bio1..bio19) summarise climate in
ways that matter to plants, e.g. bio1 = annual mean temperature, bio12 = annual
rainfall, bio15 = how seasonal the rain is. Full list with definitions:
https://www.worldclim.org/data/bioclim.html

Outputs aligned layers bio1..bio19, elev, slope, frost_months in data/processed/rasters.
"""
from __future__ import annotations

import zipfile

import numpy as np
import rasterio
import requests
from tqdm import tqdm  # progress bars for long downloads

from src.config import DATA_RAW, WC_RES
from src.data import grid

BASE = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"


def _download(url, dest):
    """Download a (possibly large) file once, with a progress bar.

    We write to a temporary ".part" file and rename it only when complete, so an
    interrupted download never leaves a broken file that looks finished.
    Other modules (soilgrids, boundaries) reuse this helper.
    """
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:  # stream: don't hold it all in memory
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):  # 1 << 20 bytes = 1 MB at a time
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def _read_member(zpath, member):
    """Read one GeoTIFF straight out of a .zip file, without unzipping to disk."""
    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as fh, rasterio.MemoryFile(fh.read()) as mem, mem.open() as src:
            a = src.read(1).astype("float32")
            nod = src.nodata
    # Replace the file's "no data" marker (ocean cells) with NaN
    if nod is not None:
        a[a == nod] = np.nan
    a[a < -1e30] = np.nan  # some files use a huge negative number instead
    return a


def slope_degrees(elev: np.ndarray) -> np.ndarray:
    """Steepness of the land in degrees, computed from the elevation map.

    np.gradient gives the change in elevation per cell in each direction. Dividing
    by the cell size in metres gives rise/run, and arctan(rise/run) is the angle.
    Tea is often grown on slopes, which drain well, so slope may matter.
    """
    lat = 90 - (np.arange(elev.shape[0]) + 0.5) * grid.GRID_RES
    # cell width shrinks toward the poles; floor at 0.5 km to avoid dividing by ~0
    dx = np.maximum(grid.cell_area_km(lat)[0], 0.5)[:, None] * 1000.0
    dy = grid.GRID_RES * 111_320.0
    gy, gx = np.gradient(elev)
    s = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))  # hypot = sqrt(a^2 + b^2)
    return s.astype("float32")


def build(force: bool = False):
    """Download WorldClim zips and write each variable as its own aligned layer."""
    bio_zip = _download(f"{BASE}/wc2.1_{WC_RES}_bio.zip", DATA_RAW / f"wc2.1_{WC_RES}_bio.zip")
    elev_zip = _download(f"{BASE}/wc2.1_{WC_RES}_elev.zip", DATA_RAW / f"wc2.1_{WC_RES}_elev.zip")
    tmin_zip = _download(f"{BASE}/wc2.1_{WC_RES}_tmin.zip", DATA_RAW / f"wc2.1_{WC_RES}_tmin.zip")

    # The 19 bioclimatic variables
    for i in range(1, 20):
        name = f"bio{i}"
        if force or not grid.exists(name):
            grid.write(name, _read_member(bio_zip, f"wc2.1_{WC_RES}_bio_{i}.tif"))

    # Elevation and slope. Slope is computed with ocean set to 0, then ocean is
    # put back to NaN (multiplying by NaN gives NaN, by 1 leaves the value alone).
    if force or not grid.exists("elev"):
        elev = _read_member(elev_zip, f"wc2.1_{WC_RES}_elev.tif")
        grid.write("elev", elev)
        grid.write("slope", slope_degrees(np.nan_to_num(elev, nan=0.0)) * np.where(np.isnan(elev), np.nan, 1))

    # Frost: tea bushes are damaged by hard frost, so we count, for each cell,
    # how many of the 12 months have an average minimum temperature below 0 °C.
    if force or not grid.exists("frost_months"):
        months = [_read_member(tmin_zip, f"wc2.1_{WC_RES}_tmin_{m:02d}.tif") for m in range(1, 13)]
        stack = np.stack(months)                    # shape (12, rows, cols)
        fm = (stack < 0).sum(0).astype("float32")   # True counts as 1, summed over months
        fm[np.isnan(stack[0])] = np.nan
        grid.write("frost_months", fm)


if __name__ == "__main__":
    build()
