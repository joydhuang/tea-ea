"""Clean and spatially thin GBIF records (Plan §3 caveats, Phase 1).

Raw GBIF data is messy. Some points sit in the ocean, some are botanic-garden
plants far from any farm, and some are placed at a country's centre because the
collector only wrote "China". A model trained on those would learn the wrong
thing, so each filter below removes one kind of problem and we log how many
records each step dropped (see notebook 01 for the table).

Output: data/processed/occurrences.parquet

Background reading: the CoordinateCleaner paper explains these standard checks:
Zizka et al. (2019), https://doi.org/10.1111/2041-210X.13152
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DATA_PROC
from src.data import boundaries, grid

# GBIF flags suspicious coordinates with "issue" codes. Any record with one of these is dropped.
# Full list: https://gbif.github.io/gbif-api/apidocs/org/gbif/api/vocabulary/OccurrenceIssue.html
BAD_ISSUES = {"ZERO_COORDINATE", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE",
              "PRESUMED_SWAPPED_COORDINATE", "PRESUMED_NEGATED_LATITUDE",
              "PRESUMED_NEGATED_LONGITUDE", "COUNTRY_COORDINATE_MISMATCH"}
DROP_BASIS = {"FOSSIL_SPECIMEN", "LIVING_SPECIMEN"}  # living = botanic-garden plants

# Proxy labels for var. sinensis (Plan §3): unlabelled records from regions where the
# China-type (small-leaf) variety is grown almost exclusively.
# A "proxy label" is an educated guess, not a measurement. We record which labels
# are guesses (variety_source = "proxy") so later results can be read with caution.
SINENSIS_PROVINCES = {"zhejiang", "fujian", "anhui", "jiangsu", "jiangxi", "hubei", "henan",
                      "shandong", "shaanxi"}
SINENSIS_COUNTRIES = {"JP", "KR", "GE", "TR", "IR", "AZ"}
# Proxy labels for var. assamica: unlabelled records from Assam / Xishuangbanna-type lowland tropics
ASSAMICA_PROVINCES = {"assam", "meghalaya", "tripura"}


def haversine_km(lon1, lat1, lon2, lat2):
    """Distance in km between points on a sphere (the "great-circle" distance).

    Plain Pythagoras doesn't work on lon/lat because the Earth is round.
    Formula explained: https://en.wikipedia.org/wiki/Haversine_formula
    """
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))  # 6371 km = Earth's radius


def thin(df: pd.DataFrame, cell_km: float = 5.0, seed: int = 0) -> pd.DataFrame:
    """Keep one record per ~cell_km x cell_km cell (equal-area-ish grid).

    Why thin? Well-studied places (e.g. one famous tea garden) can have hundreds
    of records. Without thinning, the model would think that garden's climate
    is the *only* good climate for tea. This is called sampling bias.
    """
    deg = cell_km / 111.32  # km -> degrees of latitude
    gy = np.floor(df.lat / deg)
    # multiply by cos(lat) so cells are about cell_km wide at every latitude
    gx = np.floor(df.lon * np.cos(np.radians(df.lat)) / deg)
    # prefer labelled records within a cell:
    # shuffle (so ties are broken randomly), then put records with a variety label first
    df = df.sample(frac=1, random_state=seed)
    df = df.assign(_lab=df.variety.notna().astype(int)).sort_values("_lab", ascending=False)
    # .duplicated() is True for the 2nd, 3rd, ... record in the same cell; keep only the first
    keep = ~pd.Series(list(zip(gx[df.index], gy[df.index])), index=df.index).duplicated()
    return df[keep].drop(columns="_lab")


def proxy_variety(row) -> tuple[str | None, str]:
    """Guess the variety of an unlabelled record from where it was found.

    Returns (variety or None, where the label came from: "label", "proxy" or "none").
    """
    if isinstance(row.variety, str):  # the record already names its variety
        return row.variety, "label"
    prov = str(row.stateProvince or "").lower()
    if row.country == "CN" and any(p in prov for p in SINENSIS_PROVINCES):
        return "sinensis", "proxy"
    if row.country in SINENSIS_COUNTRIES:
        return "sinensis", "proxy"
    high = pd.notna(row.elev) and row.elev > 1000
    # Darjeeling (high hills of West Bengal) grows mainly China-type tea
    if row.country == "IN" and ("darjeeling" in prov or ("west bengal" in prov and high)):
        return "sinensis", "proxy"
    if row.country == "IN" and any(p in prov for p in ASSAMICA_PROVINCES):
        return "assamica", "proxy"
    return None, "none"


def clean(raw: pd.DataFrame, min_year: int = 1900, max_unc_m: float = 5000,
          centroid_km: float = 5.0, thin_km: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean occurrences, log of how many records each filter removed).

    Each step keeps the rows that pass, then appends (step name, rows left) to `log`.
    """
    log = []
    d = raw.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon"}).copy()
    log.append(("raw", len(d)))
    d = d.dropna(subset=["lat", "lon"])
    d = d[~d.basisOfRecord.isin(DROP_BASIS)]  # ~ means "not"
    log.append(("drop fossil/living specimens", len(d)))
    # Keep records whose location is accurate to within 5 km (or that don't say)
    unc = d.coordinateUncertaintyInMeters
    d = d[unc.isna() | (unc < max_unc_m)]
    log.append((f"coord uncertainty < {max_unc_m/1000:g} km (or unknown)", len(d)))
    # 1900 rather than 1970: see the README ("Year filter") for why
    d = d[d.year.isna() | (d.year >= min_year)]
    log.append((f"year >= {min_year} (or unknown)", len(d)))
    # set(...) & BAD_ISSUES is the overlap between this record's issues and the bad ones
    d = d[~d.issues.apply(lambda s: bool(set(json.loads(s)) & BAD_ISSUES))]
    log.append(("drop GBIF coordinate issues", len(d)))

    # drop records at country centroids
    # (a record placed exactly at the middle of "India" tells us nothing about where tea grows)
    ct = boundaries.code_table()
    cen = ct.set_index("iso2")[["lon", "lat"]]
    m = d.countryCode.map(cen.lon), d.countryCode.map(cen.lat)
    dist = haversine_km(d.lon.astype(float).values, d.lat.astype(float).values,
                        m[0].astype(float).values, m[1].astype(float).values)
    d = d[~(dist < centroid_km)]
    log.append((f"drop within {centroid_km:g} km of country centroid", len(d)))

    # must fall on land with climate data; assign country from the raster
    r, c = grid.rowcol(d.lon.values, d.lat.values)
    bio1 = grid.read("bio1")[r, c]       # annual mean temperature (NaN over the sea)
    ph = grid.read("soil_ph")[r, c]      # soil pH (NaN where SoilGrids has no data)
    code = grid.read("country")[r, c]
    # Use the country the point actually falls in, not what the collector typed
    d = d.assign(country=pd.Series(code, index=d.index).map(ct.set_index("code").iso2))
    d["country"] = d["country"].fillna(d.countryCode)
    d = d[~np.isnan(bio1) & ~np.isnan(ph)]
    log.append(("on land with climate + soil data", len(d)))

    d = d.loc[~d[["lon", "lat"]].round(4).duplicated()]  # exact repeats of the same point
    log.append(("deduplicate coordinates", len(d)))
    d = thin(d, thin_km)
    log.append((f"spatial thinning ({thin_km:g} km cells)", len(d)))

    d = d.reset_index(drop=True)
    d["elev"] = pd.to_numeric(d["elevation"], errors="coerce")  # text -> number (bad values -> NaN)
    pv = d.apply(proxy_variety, axis=1, result_type="expand")
    d["variety_model"], d["variety_source"] = pv[0], pv[1]
    keep = ["key", "lon", "lat", "country", "stateProvince", "year", "basisOfRecord",
            "variety", "variety_model", "variety_source"]
    return d[keep], pd.DataFrame(log, columns=["step", "n_records"])


def build(force: bool = False):
    """Clean once and save to disk; later calls just reload the saved table."""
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
