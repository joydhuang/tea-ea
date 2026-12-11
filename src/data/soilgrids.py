"""ISRIC SoilGrids 2.0 soil layers (Plan §3, Phase 1).

Uses the official 5 km aggregated GeoTIFFs (Homolosine projection) from
files.isric.org, reprojects them onto the common 5' grid and computes the
0-30 cm depth-weighted mean of each property in conventional units.
The REST point API (rest.isric.org) is also wrapped for spot checks; it is
rate-limited (~5 requests/min) so it is not used for bulk extraction.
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
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}
# property -> (divisor to conventional unit, output name, unit)
PROPS = {
    "phh2o": (10, "soil_ph", "pH"),
    "soc": (10, "soil_soc", "g/kg"),
    "nitrogen": (100, "soil_n", "g/kg"),
    "cec": (10, "soil_cec", "cmol(c)/kg"),
    "clay": (10, "soil_clay", "%"),
    "sand": (10, "soil_sand", "%"),
    "silt": (10, "soil_silt", "%"),
    "bdod": (100, "soil_bdod", "g/cm3"),
    "cfvo": (10, "soil_cfvo", "% vol"),
}


def _to_grid(src_path) -> np.ndarray:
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
    folder = DATA_RAW / "soilgrids"
    folder.mkdir(exist_ok=True)
    for prop, (div, out, _unit) in PROPS.items():
        if grid.exists(out) and not force:
            continue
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
        with np.errstate(invalid="ignore", divide="ignore"):
            grid.write(out, np.where(wsum > 0, acc / wsum, np.nan))


def point_query(lon: float, lat: float, prop: str = "phh2o", depth: str = "0-5cm") -> float | None:
    """Single-point REST query (rate-limited; for validation only)."""
    r = requests.get("https://rest.isric.org/soilgrids/v2.0/properties/query",
                     params={"lon": lon, "lat": lat, "property": prop, "depth": depth, "value": "mean"},
                     timeout=60)
    r.raise_for_status()
    layer = r.json()["properties"]["layers"][0]
    v = layer["depths"][0]["values"]["mean"]
    return None if v is None else v / layer["unit_measure"]["d_factor"]


if __name__ == "__main__":
    build()
