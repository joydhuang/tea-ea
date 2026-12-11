"""Download Camellia sinensis occurrences from the GBIF occurrence API (Plan §4, Phase 1)."""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from src.config import DATA_RAW, GBIF_SPECIES_KEY

API = "https://api.gbif.org/v1/occurrence/search"
FIELDS = [
    "key", "decimalLatitude", "decimalLongitude", "countryCode", "stateProvince",
    "year", "basisOfRecord", "coordinateUncertaintyInMeters", "scientificName",
    "verbatimScientificName", "infraspecificEpithet", "taxonRank", "elevation",
    "datasetKey", "issues", "establishmentMeans",
]


def fetch_occurrences(taxon_key: int = GBIF_SPECIES_KEY, page: int = 300,
                      sleep: float = 0.2, max_records: int = 99_000) -> pd.DataFrame:
    """Page through every georeferenced record of the taxon (descendants included)."""
    rows, offset = [], 0
    with requests.Session() as s:
        while offset < max_records:
            r = s.get(API, params={"taxonKey": taxon_key, "hasCoordinate": "true",
                                   "limit": page, "offset": offset}, timeout=60)
            r.raise_for_status()
            js = r.json()
            for rec in js["results"]:
                rows.append({f: rec.get(f) for f in FIELDS})
            offset += page
            if js.get("endOfRecords", True):
                break
            time.sleep(sleep)
    df = pd.DataFrame(rows)
    df["issues"] = df["issues"].apply(lambda x: json.dumps(x or []))
    return df


def variety_label(row) -> str | None:
    """Return 'assamica', 'sinensis' or None from the record's names."""
    txt = " ".join(str(row.get(c) or "") for c in
                   ("scientificName", "verbatimScientificName", "infraspecificEpithet")).lower()
    if "assamica" in txt:
        return "assamica"
    if "var. sinensis" in txt or "var sinensis" in txt or str(row.get("infraspecificEpithet") or "").lower() == "sinensis":
        return "sinensis"
    return None


def download(force: bool = False) -> pd.DataFrame:
    out = DATA_RAW / "gbif_camellia_sinensis.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    df = fetch_occurrences()
    df["variety"] = df.apply(variety_label, axis=1)
    df.to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    d = download(force=True)
    print(len(d), "records")
    print(d.countryCode.value_counts().head(10))
    print(d.variety.value_counts(dropna=False))
