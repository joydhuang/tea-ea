# Tea-EA

Evolutionary model selection for predicting where tea (*Camellia sinensis*) can grow, from GBIF
occurrence records and SoilGrids + WorldClim data, with a China vs India comparison and
suitability maps for under-used farming regions. See [PLAN.md](PLAN.md) for the research design.

## Quick start (VS Code, Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\build_data.py          # Phase 1-3: download + clean + features (~0.5 GB)
.venv\Scripts\python scripts\run_experiments.py --quick   # Phase 4-5, ~15 min (3,000-row subsample, budget 60, 2 seeds)
.venv\Scripts\python scripts\run_experiments.py           # fuller run: budget 300, pop 30, 3 seeds (~2-4 h)
.venv\Scripts\python scripts\make_notebooks.py      # (re)generate notebooks from source
.venv\Scripts\python -m pytest tests
```

Open the folder in VS Code; `.vscode/settings.json` points the Python and Jupyter extensions at
`.venv`. Then run the notebooks in order:

| Notebook | Plan section | Contents |
|---|---|---|
| `01_eda.ipynb` | §3, Phase 1 | cleaning log, record counts, variety labels, occurrence maps |
| `02_features.ipynb` | Phases 2–3 | predictors, presence vs background, collinearity/VIF, spatial folds, random vs spatial CV |
| `03_ea_model_selection.ipynb` | §5 | NSGA-II vs GA / random / grid / Optuna / default RF; convergence, Pareto fronts, hypervolume, Wilcoxon, chosen model, East Africa hold-out |
| `04_interpretation.ipynb` | §6.1–6.3 | EA selection frequency, SHAP, grouped permutation importance |
| `05_china_vs_india.ipynb` | §6.4 | per-country EAs, SHAP rankings, cross-transfer matrix, Schoener's D |
| `06_maps.ipynb` | §7 | suitability, variety, MESS and limiting-factor maps; regional ranking |

## Layout

```
src/data/       gbif.py, soilgrids.py, climate.py, boundaries.py, clean.py, grid.py
src/features/   engineer.py (33 predictors), extract.py, background.py (pseudo-absences)
src/models/     registry.py (6 learner decoders), spatial_cv.py, final.py
src/ea/         genome.py, operators.py, fitness.py, nsga2.py, baselines.py, results.py
src/interpret/  ea_importance.py, shap_analysis.py, compare_countries.py
src/mapping/    project.py, mess.py, variety_map.py
scripts/        build_data.py, run_experiments.py, make_notebooks.py
results/        figures/, runs/<scope>/*.parquet, summary CSVs
```

## Deviations from the plan (and why)

- **Resolution.** WorldClim 5′ (~9 km) and SoilGrids' official 5 km aggregates instead of 30″ and
  250 m, which would be ~10 GB of downloads. Outputs are regional screening, which the plan
  already recommends. `src/config.py` holds the grid; finer data can be swapped in.
- **SoilGrids access.** The REST point API is rate-limited (~5 requests/min), so bulk values come
  from the GeoTIFFs at `files.isric.org`; `soilgrids.point_query` is kept for spot checks.
- **Frost.** `frost_months` = months with WorldClim mean Tmin < 0 °C.
- **NSGA-II** is implemented directly (`src/ea/nsga2.py`) instead of DEAP/pymoo, because the
  mixed genome needs custom operators (learner-aware SBX, learner-switch mutation).
- **Budget.** Methods are compared on the same number of *unique* model evaluations (cached
  duplicates are free). The default run is a quick configuration; raise `--budget`, `--pop`
  and `--seeds` for the final report (5–10 seeds are needed for Wilcoxon p < 0.05).
- **Variety model.** A discriminative P(*assamica* | environment) model trained on labelled plus
  proxy-labelled presences, applied only where the species model predicts suitability.
- **Year filter.** Records are kept from 1900 on, not 1970: 990 of China's 1,406 GBIF records are
  pre-1970 herbarium specimens, and tea-growing areas are stable over decades. With 1970, China
  keeps 145 thinned presences; with 1900, 373. India has only ~50 distinct thinned locations
  either way, so India-only results are indicative only.
- **Quick mode.** `--quick` subsamples each training table to 3,000 rows (half presences) and
  uses budget 60, population 12 and 2 seeds. The results in `results/` come from this mode.
- **Hold-out.** Kenya, Rwanda, Malawi, Uganda and Tanzania are excluded from all training and
  model selection.
