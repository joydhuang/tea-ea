"""Natural Earth country polygons -> country-code raster and centroids (Plan §3)."""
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
    for k in ("ISO_A2_EH", "ISO_A2", "WB_A2"):
        v = rec.get(k)
        if v and v not in ("-99", "-1"):
            return v
    return "XX"


def load_countries():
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
        out.append({"iso2": _iso2(rec), "name": rec.get("NAME"), "geometry": sr.shape.__geo_interface__})
    return out


def build(force: bool = False):
    codes_csv = DATA_PROC / "country_codes.csv"
    if grid.exists("country") and codes_csv.exists() and not force:
        return code_table()
    countries = load_countries()
    iso = sorted({c["iso2"] for c in countries})
    code_of = {c: i + 1 for i, c in enumerate(iso)}
    shapes = [(c["geometry"], code_of[c["iso2"]]) for c in countries]
    arr = rasterize(shapes, out_shape=(GRID_HEIGHT, GRID_WIDTH), transform=grid.TRANSFORM,
                    fill=0, dtype="int32", all_touched=False)
    grid.write("country", arr.astype("int32"), dtype="int32", nodata=0)

    # centroids (mean of cell centres; used to drop records placed at country centroids)
    rows, cols = np.nonzero(arr)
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
    t = pd.read_csv(DATA_PROC / "country_codes.csv", keep_default_na=False)
    for c in ("lon", "lat"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t


if __name__ == "__main__":
    print(build(force=True).head())
