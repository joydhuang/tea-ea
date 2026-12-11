"""Clean and spatially thin GBIF records (Plan §3 caveats, Phase 1).

Output: data/processed/occurrences.parquet
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DATA_PROC
from src.data import boundaries, grid

BAD_ISSUES = {"ZERO_COORDINATE", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE",
              "PRESUMED_SWAPPED_COORDINATE", "PRESUMED_NEGATED_LATITUDE",
              "PRESUMED_NEGATED_LONGITUDE", "COUNTRY_COORDINATE_MISMATCH"}
DROP_BASIS = {"FOSSIL_SPECIMEN", "LIVING_SPECIMEN"}  # living = botanic-garden plants

# Proxy labels for var. sinensis (Plan §3): unlabelled records from regions where the
# China-type (small-leaf) variety is grown almost exclusively.
SINENSIS_PROVINCES = {"zhejiang", "fujian", "anhui", "jiangsu", "jiangxi", "hubei", "henan",
                      "shandong", "shaanxi"}
SINENSIS_COUNTRIES = {"JP", "KR", "GE", "TR", "IR", "AZ"}
# Proxy labels for var. assamica: unlabelled records from Assam / Xishuangbanna-type lowland tropics
ASSAMICA_PROVINCES = {"assam", "meghalaya", "tripura"}


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def thin(df: pd.DataFrame, cell_km: float = 5.0, seed: int = 0) -> pd.DataFrame:
    """Keep one record per ~cell_km x cell_km cell (equal-area-ish grid)."""
    deg = cell_km / 111.32
    gy = np.floor(df.lat / deg)
    gx = np.floor(df.lon * np.cos(np.radians(df.lat)) / deg)
    # prefer labelled records within a cell
    df = df.sample(frac=1, random_state=seed)
    df = df.assign(_lab=df.variety.notna().astype(int)).sort_values("_lab", ascending=False)
    keep = ~pd.Series(list(zip(gx[df.index], gy[df.index])), index=df.index).duplicated()
    return df[keep].drop(columns="_lab")


def proxy_variety(row) -> tuple[str | None, str]:
    if isinstance(row.variety, str):
        return row.variety, "label"
    prov = str(row.stateProvince or "").lower()
    if row.country == "CN" and any(p in prov for p in SINENSIS_PROVINCES):
        return "sinensis", "proxy"
    if row.country in SINENSIS_COUNTRIES:
        return "sinensis", "proxy"
    high = pd.notna(row.elev) and row.elev > 1000
    if row.country == "IN" and ("darjeeling" in prov or ("west bengal" in prov and high)):
        return "sinensis", "proxy"
    if row.country == "IN" and any(p in prov for p in ASSAMICA_PROVINCES):
        return "assamica", "proxy"
    return None, "none"


def clean(raw: pd.DataFrame, min_year: int = 1900, max_unc_m: float = 5000,
          centroid_km: float = 5.0, thin_km: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean occurrences, log of how many records each filter removed)."""
    log = []
    d = raw.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon"}).copy()
    log.append(("raw", len(d)))
    d = d.dropna(subset=["lat", "lon"])
    d = d[~d.basisOfRecord.isin(DROP_BASIS)]
    log.append(("drop fossil/living specimens", len(d)))
    unc = d.coordinateUncertaintyInMeters
    d = d[unc.isna() | (unc < max_unc_m)]
    log.append((f"coord uncertainty < {max_unc_m/1000:g} km (or unknown)", len(d)))
    d = d[d.year.isna() | (d.year >= min_year)]
    log.append((f"year >= {min_year} (or unknown)", len(d)))
    d = d[~d.issues.apply(lambda s: bool(set(json.loads(s)) & BAD_ISSUES))]
    log.append(("drop GBIF coordinate issues", len(d)))

    # drop records at country centroids
    ct = boundaries.code_table()
    cen = ct.set_index("iso2")[["lon", "lat"]]
    m = d.countryCode.map(cen.lon), d.countryCode.map(cen.lat)
    dist = haversine_km(d.lon.astype(float).values, d.lat.astype(float).values,
                        m[0].astype(float).values, m[1].astype(float).values)
    d = d[~(dist < centroid_km)]
    log.append((f"drop within {centroid_km:g} km of country centroid", len(d)))

    # must fall on land with climate data; assign country from the raster
    r, c = grid.rowcol(d.lon.values, d.lat.values)
    bio1 = grid.read("bio1")[r, c]
    ph = grid.read("soil_ph")[r, c]
    code = grid.read("country")[r, c]
    d = d.assign(country=pd.Series(code, index=d.index).map(ct.set_index("code").iso2))
    d["country"] = d["country"].fillna(d.countryCode)
    d = d[~np.isnan(bio1) & ~np.isnan(ph)]
    log.append(("on land with climate + soil data", len(d)))

    d = d.loc[~d[["lon", "lat"]].round(4).duplicated()]
    log.append(("deduplicate coordinates", len(d)))
    d = thin(d, thin_km)
    log.append((f"spatial thinning ({thin_km:g} km cells)", len(d)))

    d = d.reset_index(drop=True)
    d["elev"] = pd.to_numeric(d["elevation"], errors="coerce")
    pv = d.apply(proxy_variety, axis=1, result_type="expand")
    d["variety_model"], d["variety_source"] = pv[0], pv[1]
    keep = ["key", "lon", "lat", "country", "stateProvince", "year", "basisOfRecord",
            "variety", "variety_model", "variety_source"]
    return d[keep], pd.DataFrame(log, columns=["step", "n_records"])


def build(force: bool = False):
    from src.data import gbif
    out = DATA_PROC / "occurrences.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    occ, log = clean(gbif.download())
    occ.to_parquet(out, index=False)
    log.to_csv(DATA_PROC / "cleaning_log.csv", index=False)
    return occ


if __name__ == "__main__":
    o = build(force=True)
    print(pd.read_csv(DATA_PROC / "cleaning_log.csv"))
    print(o.country.value_counts().head(10))
