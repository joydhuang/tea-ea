"""ISRIC SoilGrids 2.0 soil layers (Plan §3, Phase 1).

SoilGrids (https://soilgrids.org) is a global map of soil properties, itself
predicted by machine learning from ~240,000 soil samples. Tea is unusual: it
likes *acidic* soil (pH about 4.5-5.5), so soil matters as much as climate here.

Uses the official 5 km aggregated GeoTIFFs (Homolosine projection) from
files.isric.org, reprojects them onto the common 5' grid and computes the
0-30 cm depth-weighted mean of each property in conventional units.
The REST point API (rest.isric.org) is also wrapped for spot checks; it is
rate-limited (~5 requests/min) so it is not used for bulk extraction.

SoilGrids FAQ (units, depths): https://www.isric.org/explore/soilgrids/faq-soilgrids
"""
from __future__ import annotations

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject

from src.config import DATA_RAW, GRID_HEIGHT, GRID_WIDTH
from src.data import grid
from src.data.climate import _download

BASE = "https://files.isric.org/soilgrids/latest/data_aggregated/5000m"
# SoilGrids gives each property at several depths. Tea roots are mostly in the top
# 30 cm, so we average the three top layers, weighting each by its thickness (cm).
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}
# property -> (divisor to conventional unit, output name, unit)
# SoilGrids stores integers to save space, e.g. pH 5.3 is stored as 53, hence "divide by 10".
PROPS = {
    "phh2o": (10, "soil_ph", "pH"),           # acidity
    "soc": (10, "soil_soc", "g/kg"),          # soil organic carbon
    "nitrogen": (100, "soil_n", "g/kg"),      # total nitrogen
    "cec": (10, "soil_cec", "cmol(c)/kg"),    # cation exchange capacity: how well soil holds nutrients
    "clay": (10, "soil_clay", "%"),           # texture: clay / sand / silt fractions
    "sand": (10, "soil_sand", "%"),
    "silt": (10, "soil_silt", "%"),
    "bdod": (100, "soil_bdod", "g/cm3"),      # bulk density: how compacted the soil is
    "cfvo": (10, "soil_cfvo", "% vol"),       # coarse fragments: stones and gravel
}


def _to_grid(src_path) -> np.ndarray:
    """Re-project a SoilGrids file onto our lon/lat grid.

    SoilGrids uses a different map projection ("Homolosine") from WorldClim, so the
    cells don't line up. `reproject` resamples it onto our grid; "average" means
    each of our cells takes the mean of the SoilGrids cells that fall inside it.
    """
    dst = np.full((GRID_HEIGHT, GRID_WIDTH), np.nan, dtype="float32")
    with rasterio.open(src_path) as src:
        a = src.read(1).astype("float32")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=grid.TRANSFORM, dst_crs=grid.CRS, dst_nodata=np.nan,
                  resampling=Resampling.average)
    return dst


def build(force: bool = False):
    """For each property: download 3 depths, convert units, and save their weighted mean."""
    folder = DATA_RAW / "soilgrids"
    folder.mkdir(exist_ok=True)
    for prop, (div, out, _unit) in PROPS.items():
        if grid.exists(out) and not force:
            continue
        # Weighted mean = sum(value * weight) / sum(weight), computed cell by cell.
        # We only add a depth where it has data, so one missing depth doesn't blank a cell.
        acc, wsum = None, None
        for depth, w in DEPTHS.items():
            fn = f"{prop}_{depth}_mean_5000.tif"
            p = _download(f"{BASE}/{prop}/{fn}", folder / fn)
            a = _to_grid(p) / div
            valid = ~np.isnan(a)
            if acc is None:
                acc = np.zeros_like(a)
                wsum = np.zeros_like(a)
            acc[valid] += a[valid] * w
            wsum[valid] += w
        with np.errstate(invalid="ignore", divide="ignore"):  # silence 0/0 warnings; we handle them
            grid.write(out, np.where(wsum > 0, acc / wsum, np.nan))


def point_query(lon: float, lat: float, prop: str = "phh2o", depth: str = "0-5cm") -> float | None:
    """Single-point REST query (rate-limited; for validation only).

    Useful to double-check one location against the official API, e.g.
    point_query(120.15, 30.25) for a tea field near Hangzhou.
    """
    r = requests.get("https://rest.isric.org/soilgrids/v2.0/properties/query",
                     params={"lon": lon, "lat": lat, "property": prop, "depth": depth, "value": "mean"},
                     timeout=60)
    r.raise_for_status()
    layer = r.json()["properties"]["layers"][0]
    v = layer["depths"][0]["values"]["mean"]
    return None if v is None else v / layer["unit_measure"]["d_factor"]


if __name__ == "__main__":
    build()
