"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RASTER_DIR = DATA_PROC / "rasters"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
CACHE = RESULTS / "cache"

for _p in (DATA_RAW, DATA_PROC, RASTER_DIR, RESULTS, FIGURES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- grid
# All rasters are aligned to the WorldClim 5 arc-minute global grid (~9 km at
# the equator).  The plan mentions 30" WorldClim and 250 m SoilGrids, which
# would be ~10 GB of downloads; 5' climate + 5 km SoilGrids aggregates keep the
# whole project laptop-sized and is appropriate for *regional screening*.
WC_RES = "5m"
GRID_RES = 5 / 60  # degrees
GRID_WIDTH = 4320
GRID_HEIGHT = 2160
GRID_TRANSFORM = (GRID_RES, 0.0, -180.0, 0.0, -GRID_RES, 90.0)  # affine a,b,c,d,e,f

# ---------------------------------------------------------------- GBIF
GBIF_SPECIES_KEY = 3189635  # Camellia sinensis (L.) Kuntze

# ---------------------------------------------------------------- regions
CHINA, INDIA = "CN", "IN"
# Untouched geographic hold-out: East African tea growers (Plan §4.3)
HOLDOUT_COUNTRIES = ["KE", "RW", "MW", "UG", "TZ"]

# Candidate undeveloped / under-used regions (Plan §7): (lon_min, lat_min, lon_max, lat_max)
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

RANDOM_STATE = 42
