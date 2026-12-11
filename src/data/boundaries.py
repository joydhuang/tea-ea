"""Natural Earth country polygons -> country-code raster and centroids (Plan §3).

We need to know which country every grid cell is in (to split China vs India,
and to hold out East Africa). Natural Earth (https://www.naturalearthdata.com)
provides free country outlines as a "shapefile" (polygons). We "rasterize" them:
paint each polygon onto our grid, so every cell gets a country number.

Packages: pyshp (`import shapefile`) reads shapefiles; rasterio paints them.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import shapefile  # pyshp
from rasterio.features import rasterize

from src.config import DATA_PROC, DATA_RAW, GRID_HEIGHT, GRID_WIDTH
from src.data import grid
from src.data.climate import _download

NE_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"


def _iso2(rec) -> str:
    """Two-letter country code of a Natural Earth record.

    A few countries (e.g. France, Norway) have "-99" in the main code column for
    political reasons, so we try the backup columns in order.
    """
    for k in ("ISO_A2_EH", "ISO_A2", "WB_A2"):
        v = rec.get(k)
        if v and v not in ("-99", "-1"):
            return v
    return "XX"


def load_countries():
    """Download and unzip the shapefile; return a list of {iso2, name, geometry}."""
    z = _download(NE_URL, DATA_RAW / "ne_50m_admin_0_countries.zip")
    folder = DATA_RAW / "ne_50m_admin_0_countries"
    if not folder.exists():
        with zipfile.ZipFile(z) as zz:
            zz.extractall(folder)
    shp = next(folder.glob("*.shp"))
    r = shapefile.Reader(str(shp), encoding="utf-8")
    out = []
    for sr in r.iterShapeRecords():
        rec = sr.record.as_dict()
        # __geo_interface__ converts the shape to a GeoJSON-style dict that rasterio understands
        out.append({"iso2": _iso2(rec), "name": rec.get("NAME"), "geometry": sr.shape.__geo_interface__})
    return out


def build(force: bool = False):
    """Make the country raster, a code -> country lookup table, and a GeoJSON for drawing borders."""
    codes_csv = DATA_PROC / "country_codes.csv"
    if grid.exists("country") and codes_csv.exists() and not force:
        return code_table()
    countries = load_countries()
    # Rasters hold numbers, not text, so each country code gets an integer (0 = sea / no country).
    iso = sorted({c["iso2"] for c in countries})
    code_of = {c: i + 1 for i, c in enumerate(iso)}
    shapes = [(c["geometry"], code_of[c["iso2"]]) for c in countries]
    # all_touched=False: a cell gets a country only if its centre is inside that country
    arr = rasterize(shapes, out_shape=(GRID_HEIGHT, GRID_WIDTH), transform=grid.TRANSFORM,
                    fill=0, dtype="int32", all_touched=False)
    grid.write("country", arr.astype("int32"), dtype="int32", nodata=0)

    # centroids (mean of cell centres; used to drop records placed at country centroids)
    rows, cols = np.nonzero(arr)  # every land cell
    lon, lat = grid.cell_center(rows, cols)
    df = pd.DataFrame({"code": arr[rows, cols], "lon": lon, "lat": lat})
    cen = df.groupby("code")[["lon", "lat"]].mean()
    table = pd.DataFrame({"iso2": iso, "code": [code_of[c] for c in iso]}).set_index("code")
    table = table.join(cen).reset_index()
    names = {c["iso2"]: c["name"] for c in countries}
    table["name"] = table.iso2.map(names)
    table.to_csv(codes_csv, index=False)
    with open(DATA_PROC / "countries.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"iso2": c["iso2"], "name": c["name"]}, "geometry": c["geometry"]}
            for c in countries]}, f)
    return table


def code_table() -> pd.DataFrame:
    """Load the lookup table (code, iso2, lon, lat, name).

    keep_default_na=False matters: Namibia's code is "NA", which pandas would
    otherwise read as a missing value!
    """
    t = pd.read_csv(DATA_PROC / "country_codes.csv", keep_default_na=False)
    for c in ("lon", "lat"):
        t[c] = pd.to_numeric(t[c], errors="coerce")  # blanks -> NaN (tiny islands have no cells)
    return t


if __name__ == "__main__":
    print(build(force=True).head())
