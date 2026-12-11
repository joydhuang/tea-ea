"""WorldClim 2.1 bioclim, monthly Tmin and elevation at 5' (Plan §3, Phase 1).

Outputs aligned layers bio1..bio19, elev, slope, frost_months in data/processed/rasters.
"""
from __future__ import annotations

import zipfile

import numpy as np
import rasterio
import requests
from tqdm import tqdm

from src.config import DATA_RAW, WC_RES
from src.data import grid

BASE = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"


def _download(url, dest):
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def _read_member(zpath, member):
    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as fh, rasterio.MemoryFile(fh.read()) as mem, mem.open() as src:
            a = src.read(1).astype("float32")
            nod = src.nodata
    if nod is not None:
        a[a == nod] = np.nan
    a[a < -1e30] = np.nan
    return a


def slope_degrees(elev: np.ndarray) -> np.ndarray:
    lat = 90 - (np.arange(elev.shape[0]) + 0.5) * grid.GRID_RES
    dx = np.maximum(grid.cell_area_km(lat)[0], 0.5)[:, None] * 1000.0
    dy = grid.GRID_RES * 111_320.0
    gy, gx = np.gradient(elev)
    s = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    return s.astype("float32")


def build(force: bool = False):
    bio_zip = _download(f"{BASE}/wc2.1_{WC_RES}_bio.zip", DATA_RAW / f"wc2.1_{WC_RES}_bio.zip")
    elev_zip = _download(f"{BASE}/wc2.1_{WC_RES}_elev.zip", DATA_RAW / f"wc2.1_{WC_RES}_elev.zip")
    tmin_zip = _download(f"{BASE}/wc2.1_{WC_RES}_tmin.zip", DATA_RAW / f"wc2.1_{WC_RES}_tmin.zip")

    for i in range(1, 20):
        name = f"bio{i}"
        if force or not grid.exists(name):
            grid.write(name, _read_member(bio_zip, f"wc2.1_{WC_RES}_bio_{i}.tif"))

    if force or not grid.exists("elev"):
        elev = _read_member(elev_zip, f"wc2.1_{WC_RES}_elev.tif")
        grid.write("elev", elev)
        grid.write("slope", slope_degrees(np.nan_to_num(elev, nan=0.0)) * np.where(np.isnan(elev), np.nan, 1))

    if force or not grid.exists("frost_months"):
        months = [_read_member(tmin_zip, f"wc2.1_{WC_RES}_tmin_{m:02d}.tif") for m in range(1, 13)]
        stack = np.stack(months)
        fm = (stack < 0).sum(0).astype("float32")
        fm[np.isnan(stack[0])] = np.nan
        grid.write("frost_months", fm)


if __name__ == "__main__":
    build()
