"""Phase 1-3: download, clean, extract features, sample background, assign spatial folds.

Run once from the project folder:   .venv\\Scripts\\python scripts\\build_data.py
It downloads ~0.5 GB the first time; later runs reuse the downloaded files.
Every step saves its output, so if something fails you can rerun and it picks up where it stopped.
"""
import sys, time
from pathlib import Path
# Let Python find the `src` package when this file is run as a script from any folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import boundaries, climate, soilgrids, gbif, clean
from src.features import background

t = time.time()
print("[1] WorldClim"); climate.build()        # 19 climate layers + elevation, slope, frost
print("[2] SoilGrids"); soilgrids.build()      # 9 soil layers, 0-30 cm average
print("[3] Boundaries"); boundaries.build()    # which country each cell is in
print("[4] GBIF"); raw = gbif.download(); print(len(raw), "raw records")  # tea occurrence records
print("[5] Clean + thin"); occ = clean.build(force=True); print(len(occ), "clean records")
# presences + background points + 33 features + East Africa holdout + spatial folds
print("[6] Background + folds"); df = background.build(force=True); print(df.groupby(["split", "y"]).size())
print(f"done in {time.time()-t:.0f}s")
