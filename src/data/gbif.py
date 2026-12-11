"""Download Camellia sinensis occurrences from the GBIF occurrence API (Plan §4, Phase 1).

GBIF (the Global Biodiversity Information Facility, https://www.gbif.org) collects
records of "this species was seen here" from museums, herbaria, surveys and
citizen scientists. Each record has a latitude/longitude, a year, and notes on
how it was collected. These are our *presence* points: places tea is known to grow.

We use GBIF's free web API, which returns JSON in pages of up to 300 records.
API docs: https://techdocs.gbif.org/en/openapi/v1/occurrence
Packages: requests (web calls), pandas (tables).
"""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from src.config import DATA_RAW, GBIF_SPECIES_KEY

API = "https://api.gbif.org/v1/occurrence/search"
# The columns we keep from each record. GBIF returns ~100 fields; these are the
# ones we need for location, quality filtering and variety labels.
FIELDS = [
    "key", "decimalLatitude", "decimalLongitude", "countryCode", "stateProvince",
    "year", "basisOfRecord", "coordinateUncertaintyInMeters", "scientificName",
    "verbatimScientificName", "infraspecificEpithet", "taxonRank", "elevation",
    "datasetKey", "issues", "establishmentMeans",
]


def fetch_occurrences(taxon_key: int = GBIF_SPECIES_KEY, page: int = 300,
                      sleep: float = 0.2, max_records: int = 99_000) -> pd.DataFrame:
    """Page through every georeferenced record of the taxon (descendants included).

    "Paging": the API only returns `page` records per request, so we keep asking
    for the next batch (`offset` moves forward) until GBIF says endOfRecords.
    """
    rows, offset = [], 0
    with requests.Session() as s:  # a Session reuses one connection: faster and politer
        while offset < max_records:
            r = s.get(API, params={"taxonKey": taxon_key, "hasCoordinate": "true",
                                   "limit": page, "offset": offset}, timeout=60)
            r.raise_for_status()  # stop with an error if GBIF returned e.g. 500
            js = r.json()
            for rec in js["results"]:
                # rec.get(f) returns None when a record lacks that field
                rows.append({f: rec.get(f) for f in FIELDS})
            offset += page
            if js.get("endOfRecords", True):
                break
            time.sleep(sleep)  # a short pause so we don't hammer a free public service
    df = pd.DataFrame(rows)
    # `issues` is a list per record; store it as a JSON string so it fits in a parquet column.
    df["issues"] = df["issues"].apply(lambda x: json.dumps(x or []))
    return df


def variety_label(row) -> str | None:
    """Return 'assamica', 'sinensis' or None from the record's names.

    Tea has two main varieties: var. assamica (large-leaf, Assam type, tropical
    lowlands) and var. sinensis (small-leaf, China type, cooler hills). Only a
    few GBIF records say which one they are, in the name text.
    """
    txt = " ".join(str(row.get(c) or "") for c in
                   ("scientificName", "verbatimScientificName", "infraspecificEpithet")).lower()
    if "assamica" in txt:
        return "assamica"
    if "var. sinensis" in txt or "var sinensis" in txt or str(row.get("infraspecificEpithet") or "").lower() == "sinensis":
        return "sinensis"
    return None  # most records: variety unknown


def download(force: bool = False) -> pd.DataFrame:
    """Download once and save; afterwards just reload the saved file (unless force=True)."""
    out = DATA_RAW / "gbif_camellia_sinensis.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    df = fetch_occurrences()
    df["variety"] = df.apply(variety_label, axis=1)  # axis=1: apply to each row
    df.to_parquet(out, index=False)
    return df


# Running `python -m src.data.gbif` re-downloads and prints a quick summary.
if __name__ == "__main__":
    d = download(force=True)
    print(len(d), "records")
    print(d.countryCode.value_counts().head(10))
    print(d.variety.value_counts(dropna=False))
