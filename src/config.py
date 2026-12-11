"""Project-wide settings: folder paths, the map grid, and the regions we study.

Every other file imports from here, so if you want to change *where* data lives
or *which* countries are held out, this is the only file you need to edit.
"""
from pathlib import Path

# ---------------------------------------------------------------- folders
# `__file__` is this file (src/config.py); .parents[1] goes up two levels to the
# project root, so the paths work no matter where you run the code from.
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"            # downloads, untouched (GBIF, WorldClim, SoilGrids)
DATA_PROC = ROOT / "data" / "processed"     # cleaned tables we build from the raw data
RASTER_DIR = DATA_PROC / "rasters"          # one GeoTIFF "map layer" per variable
RESULTS = ROOT / "results"                  # experiment outputs (tables)
FIGURES = RESULTS / "figures"               # saved plots
CACHE = RESULTS / "cache"                   # saved model scores so we never fit the same model twice

# Create the folders the first time the project runs (exist_ok means "no error if it's already there").
for _p in (DATA_RAW, DATA_PROC, RASTER_DIR, RESULTS, FIGURES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- grid
# A *raster* is a map stored as a 2-D array: each cell holds one number
# (e.g. average temperature). To compare layers cell by cell, every raster must
# use the same grid. We use WorldClim's 5 arc-minute grid: 5/60 of a degree per
# cell, about 9 km at the equator, which gives 4320 columns x 2160 rows for the
# whole world.
#
# The original plan mentions 30" WorldClim and 250 m SoilGrids, which would be
# ~10 GB of downloads; 5' climate + 5 km SoilGrids aggregates keep the whole
# project laptop-sized and is appropriate for *regional screening*.
WC_RES = "5m"
GRID_RES = 5 / 60  # degrees per cell
GRID_WIDTH = 4320   # 360 degrees of longitude / GRID_RES
GRID_HEIGHT = 2160  # 180 degrees of latitude  / GRID_RES
# An "affine transform" turns (row, col) into (lon, lat). Read it as:
# lon = -180 + col * GRID_RES,  lat = 90 - row * GRID_RES  (row 0 is the North Pole).
GRID_TRANSFORM = (GRID_RES, 0.0, -180.0, 0.0, -GRID_RES, 90.0)  # affine a,b,c,d,e,f

# ---------------------------------------------------------------- GBIF
# GBIF gives every species a numeric ID. This one is the tea plant.
# Look it up yourself: https://www.gbif.org/species/3189635
GBIF_SPECIES_KEY = 3189635  # Camellia sinensis (L.) Kuntze

# ---------------------------------------------------------------- regions
# Two-letter ISO country codes (https://en.wikipedia.org/wiki/ISO_3166-1_alpha-2).
CHINA, INDIA = "CN", "IN"
# Untouched geographic hold-out: East African tea growers (Plan §4.3).
# Records from these countries are NEVER used for training or for choosing a
# model. At the very end we ask: does the model find East Africa's tea regions
# without ever having seen them? That is our most honest test.
HOLDOUT_COUNTRIES = ["KE", "RW", "MW", "UG", "TZ"]

# Candidate undeveloped / under-used regions (Plan §7) that we map at the end.
# Each box is (lon_min, lat_min, lon_max, lat_max): west, south, east, north edges.
CANDIDATE_REGIONS = {
    "Ethiopia western highlands": (34.0, 5.5, 39.0, 10.5),
    "Eastern DRC (Kivu)": (27.0, -5.0, 30.0, 1.0),
    "Burundi": (28.9, -4.5, 30.9, -2.3),
    "Northern Mozambique": (34.5, -17.0, 40.5, -10.5),
    "Madagascar highlands": (45.5, -23.0, 49.5, -14.0),
    "Myanmar (Shan)": (96.0, 19.0, 100.5, 24.0),
    "Laos": (100.0, 14.0, 107.7, 22.5),
    "Nepal eastern hills": (85.5, 26.3, 88.2, 28.2),
    "Papua New Guinea highlands": (142.0, -7.5, 147.0, -5.0),
    "Colombia (Andes)": (-77.5, 1.0, -72.5, 8.0),
    "Peru (eastern Andes)": (-79.5, -14.0, -72.0, -5.0),
}
EAST_AFRICA_BBOX = (28.5, -17.5, 42.0, 5.5)

# One fixed random seed so anyone who reruns the project gets the same numbers.
RANDOM_STATE = 42
