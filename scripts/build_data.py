"""Phase 1-3: download, clean, extract features, sample background, assign spatial folds."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import boundaries, climate, soilgrids, gbif, clean
from src.features import background

t = time.time()
print("[1] WorldClim"); climate.build()
print("[2] SoilGrids"); soilgrids.build()
print("[3] Boundaries"); boundaries.build()
print("[4] GBIF"); raw = gbif.download(); print(len(raw), "raw records")
print("[5] Clean + thin"); occ = clean.build(force=True); print(len(occ), "clean records")
print("[6] Background + folds"); df = background.build(force=True); print(df.groupby(["split", "y"]).size())
print(f"done in {time.time()-t:.0f}s")
