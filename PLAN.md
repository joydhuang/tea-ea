# Tea-EA: Project Plan

**Evolutionary model selection for predicting where tea can grow, from occurrence records and soil and climate data, with a comparison of China and India and a look at undeveloped farming regions**

---

## 1. Research questions

1. **Prediction.** Given a location's soil and climate, can we predict whether tea (*Camellia sinensis*) can be grown there, and which variety (*var. sinensis*, the China type, or *var. assamica*, the Assam type) suits it better?
2. **Evolutionary model selection.** Can an evolutionary algorithm (EA) find a better model than hand-tuning or random search? Here "model" means the learner, its hyperparameters and the subset of environmental variables it uses.
3. **Interpretation.** Using the model the EA picks, which soil and climate factors matter most for tea? **Are they the same in China and India?**
4. **Application.** Which undeveloped or under-used farming regions have soil and climate suited to tea, and for which variety?

---

## 2. What the EA is used for (summary)

The EA **does not predict tea suitability directly.** It searches the space of possible models and finds the best one, so it works as an automated model-selection and feature-selection engine (AutoML by evolution).

```
             ┌──────────────── EA (NSGA-II / GA) ────────────────┐
 genome  ──► │ learner type + hyperparameters + feature mask     │
             │        │                                          │
             │        ▼                                          │
             │ train on spatial CV folds → fitness:              │
             │   (1) maximize spatial-CV AUC/TSS                 │
             │   (2) minimize # of features (interpretability)   │
             └──────────────┬────────────────────────────────────┘
                            ▼
              Pareto front of good, simple models
                            ▼
     pick final model → SHAP / permutation importance → China vs India
                            ▼
          project onto candidate regions → suitability maps
```

The EA also gives an **importance signal of its own**: how often each soil or climate variable survives selection across the final Pareto-optimal population. Section 6 compares this with SHAP.

---

## 3. Data

All sources below are free, and this environment can reach them (GBIF and SoilGrids were checked on 2026-12-11).

| Layer | Source | Variables | Resolution |
|---|---|---|---|
| **Tea occurrences** | GBIF API (`api.gbif.org`) | lat/lon, variety, country, year, basis of record | points |
| **Soil** | ISRIC SoilGrids 2.0 (`rest.isric.org`, `maps.isric.org`) | pH (H₂O), soil organic carbon, nitrogen, CEC, clay/sand/silt, bulk density, coarse fragments; depths 0–5, 5–15 and 15–30 cm | 250 m |
| **Climate** | WorldClim 2.1 bioclim (`geodata.ucdavis.edu`) | BIO1–BIO19: annual mean temperature, temperature seasonality, minimum temperature of the coldest month, annual precipitation, precipitation seasonality, driest-quarter precipitation, … | 30″ (~1 km) |
| **Elevation** | WorldClim / SRTM via `geodata` | elevation, and slope derived from it | ~1 km |
| **Boundaries** | GADM (`geodata.ucdavis.edu`), Natural Earth (`naciscdn.org`) | country and province polygons | vector |

**Current GBIF counts** (*C. sinensis*, records with coordinates):

| | China | India | World |
|---|---|---|---|
| All *C. sinensis* | 1,406 | 341 | 4,769 |
| labelled *var. assamica* | 157 | 95 | |
| labelled *var. sinensis* | 5 | 8 | |

> ⚠️ **Data caveats to plan around**
> - **Variety labels are sparse.** Most records carry no variety label. Plan: (a) the main model predicts *species-level* suitability; (b) a secondary variety model uses the labelled *assamica* records plus, as a proxy label, unlabelled records from known *sinensis*-type regions (e.g. Zhejiang, Fujian, Anhui, Darjeeling at high elevation). State this assumption openly.
> - **India has about 4× fewer records than China.** Use class weights, and report per-country metrics. Consider adding plantation locations digitized from published tea-estate maps (Assam, Darjeeling, Nilgiris).
> - **Sampling bias:** records cluster near roads and research stations. Apply spatial thinning (one record per 5 km cell).
> - **Presence-only data:** there are no true absences, so generate pseudo-absences (Section 4.2).

---

## 4. Pipeline

### Phase 1: Data acquisition and cleaning (weeks 1–2)
- `src/data/gbif.py`: page through the GBIF occurrence API for China, India and worldwide. Filter: has coordinates, coordinate uncertainty < 5 km, year ≥ 1970, drop `FOSSIL_SPECIMEN`, drop records at country centroids, deduplicate.
- `src/data/soilgrids.py`: download SoilGrids rasters (WCS) cropped to the study bounding boxes, plus point queries for occurrences.
- `src/data/climate.py`: WorldClim bioclim and elevation tiles.
- Spatial thinning to one record per 5 km grid cell.
- **Output:** `data/processed/occurrences.parquet` and a stack of aligned rasters.

### Phase 2: Feature engineering (week 3)
- Extract about 30 candidate predictors per point: 19 bioclim variables, about 10 soil variables (0–30 cm depth-weighted mean), elevation and slope.
- **Domain features** from tea agronomy literature: tea prefers acidic soil (pH 4.5–5.5), more than 1,200 mm of rain a year, no hard frost, and well-drained soil. Add derived features such as `frost_months`, `ph_deviation_from_5`, `rain_deficit`.
- Check collinearity (|r| > 0.8 and VIF), but leave the final pruning to the EA.

### Phase 3: Training set design (week 3)
- **4.2 Pseudo-absences:** sample background points in the same countries at 3–10× the number of presences, stratified by distance (> 10 km from any presence), from the same ecoregions so the model doesn't just learn "ocean vs land".
- **Spatial block cross-validation:** grid blocks of about 100 km, 5 folds (`verde` or a custom implementation). This matters: random CV inflates accuracy because neighbouring points are near-duplicates.
- Hold out one region completely as a final test, e.g. **East Africa** (Kenya, Rwanda, Malawi, all major tea growers absent from training). This tests transfer to new regions directly, which is the "undeveloped regions" use case.

### Phase 4: Evolutionary model selection (weeks 4–6), the core of the project
See Section 5.

### Phase 5: Interpretation, China vs India (weeks 7–8)
See Section 6.

### Phase 6: Suitability mapping for undeveloped regions (week 9)
See Section 7.

### Phase 7: Write-up (week 10)

---

## 5. Evolutionary algorithm design

### 5.1 Representation (the genome)

A mixed-type chromosome:

```
[ learner_id | hyperparam genes (real/int) | feature mask (30 bits) ]
```

| Gene block | Values |
|---|---|
| `learner_id` | {Logistic Regression (L1), Random Forest, Gradient Boosting (XGBoost/LightGBM), SVM-RBF, MLP, MaxEnt-style penalized GLM} |
| hyperparameters | Learner-specific, encoded as normalized reals in [0,1] and decoded per learner, e.g. RF: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`; XGB: `learning_rate`, `max_depth`, `subsample`, `reg_lambda`; SVM: `C`, `gamma`; MLP: layers, width, `alpha` |
| feature mask | 1 bit per candidate soil or climate feature |
| (optional) | pseudo-absence ratio, class-weight ratio |

### 5.2 Fitness (multi-objective)

| Objective | Direction |
|---|---|
| f₁ = mean **spatial-CV AUC** (with TSS reported as well) | maximize |
| f₂ = **number of selected features** | minimize |
| (optional) f₃ = **|AUC_China − AUC_India|** | minimize, to favour models that work in both countries |

Use **NSGA-II** (DEAP or `pymoo`). It returns a **Pareto front** instead of a single winner, so the trade-off between accuracy and simplicity is visible: e.g. 0.92 AUC with 6 features vs 0.93 AUC with 22 features.

### 5.3 Operators

- **Selection:** NSGA-II crowded tournament.
- **Crossover:** uniform crossover on the feature mask; simulated binary crossover (SBX) on real-valued hyperparameters. If parents have different learners, the child takes one learner and that parent's hyperparameter block.
- **Mutation:** bit-flip on the mask (p ≈ 1/n_features); polynomial mutation on reals; learner-switch mutation at a small rate (≈ 0.05), which re-samples hyperparameters.
- **Repair:** require at least 2 features.
- **Population:** 50–100. **Generations:** 30–60. Cache fitness by genome hash, since training is the expensive step.

### 5.4 Baselines (needed to show the EA adds value)

| Method | Same evaluation budget |
|---|---|
| Default Random Forest, all features | n/a |
| Grid search | ✓ |
| Random search | ✓ |
| Bayesian optimization (Optuna TPE) | ✓ |
| Single-objective GA (AUC only) | ✓ |
| **NSGA-II (ours)** | ✓ |

Report the best AUC reached, convergence curves (best fitness against the number of evaluations), and Pareto-front hypervolume. Run each method with 5–10 random seeds, because EAs are stochastic, and compare them with a Wilcoxon test.

### 5.5 Overfitting guard
The EA optimizes on CV folds, so CV performance overstates real-world accuracy after this many evaluations. **Always report final performance on the untouched East Africa hold-out**, and optionally use nested CV.

---

## 6. Interpretation: China vs India

1. **EA-derived importance:** how often each feature is selected across the final Pareto set and across runs. A feature kept by almost every good model is robustly important.
2. **SHAP values** on the chosen model: global importance and dependence plots. Examples: how suitability changes with soil pH, and the temperature of the coldest month.
3. **Permutation importance**, grouped into *soil*, *temperature*, *precipitation* and *topography*.
4. **China vs India comparison:**
   - Run the EA **separately** on China-only and India-only data, then compare the chosen features, learners and SHAP rankings.
   - **Cross-transfer test:** train on China and predict India, then the reverse. A large drop in accuracy means the two countries' tea depends on different conditions.
   - **Hypotheses to test:**
     - *India (Assam, largely var. assamica):* driven by heat and humidity: high minimum temperatures, monsoon rainfall, low seasonality, and acidic alluvial soils.
     - *China (largely var. sinensis):* tolerates cooler, more seasonal climates; elevation and coldest-month temperature should matter more, and soil pH and organic carbon may dominate in the hilly terrain of the southeast.
   - Compare the environmental niches directly: PCA or Schoener's *D* niche-overlap statistic in environmental space.

---

## 7. Application: undeveloped farming regions

- **Candidate regions** (low current tea production, plausible climate): Ethiopia's western highlands, eastern DRC (Kivu), Burundi, northern Mozambique, Madagascar's highlands, Myanmar (Shan), Laos, Nepal's eastern hills, Papua New Guinea's highlands, and parts of Colombia and Peru.
- Project the final model onto the SoilGrids and WorldClim raster stacks to get **suitability maps** (0–1), then threshold at max-TSS.
- **Variety recommendation map:** for each cell, compare the *assamica* and *sinensis* models and report the better-suited variety (or "both" or "neither").
- **Extrapolation check:** compute MESS (multivariate environmental similarity surfaces) to flag cells whose conditions fall outside the training data, where predictions can't be trusted.
- **Limiting-factor map:** for each suitable or near-suitable cell, show which variable is limiting (e.g. "pH too high → liming won't help, but sulphur amendment might"). Local SHAP values give this.
- *(Stretch)* Add a socio-economic layer (e.g. accessibility or road-distance rasters) to rank regions by feasibility as well as suitability.

---

## 8. Repository layout

```
tea-ea/
├── PLAN.md
├── README.md
├── environment.yml / requirements.txt
├── data/
│   ├── raw/          (git-ignored)
│   └── processed/
├── src/
│   ├── data/         gbif.py, soilgrids.py, climate.py, clean.py
│   ├── features/     extract.py, engineer.py, background.py
│   ├── ea/           genome.py, operators.py, fitness.py, nsga2.py, baselines.py
│   ├── models/       registry.py (learner decoders), spatial_cv.py
│   ├── interpret/    shap_analysis.py, ea_importance.py, compare_countries.py
│   └── mapping/      project.py, mess.py, variety_map.py
├── notebooks/        01_eda.ipynb … 06_maps.ipynb
├── results/          figures, Pareto fronts, run logs
└── tests/
```

**Core libraries:** `pandas`, `geopandas`, `rasterio`, `rioxarray`, `scikit-learn`, `xgboost`/`lightgbm`, `deap` or `pymoo`, `optuna` (baseline), `shap`, `matplotlib`/`cartopy`.

---

## 9. Timeline (10 weeks)

| Week | Milestone |
|---|---|
| 1–2 | Data download, cleaning, thinning; EDA maps of China and India occurrences |
| 3 | Feature extraction, pseudo-absences, spatial CV folds |
| 4 | Genome, operators and fitness implemented; single-objective GA working |
| 5 | NSGA-II plus baselines (random, grid, Optuna) |
| 6 | Full experiment runs (multiple seeds); convergence and Pareto plots |
| 7 | SHAP, EA-importance, permutation importance |
| 8 | China vs India: separate EAs, cross-transfer, niche overlap |
| 9 | Suitability, variety and MESS maps for candidate regions; East Africa validation |
| 10 | Report and presentation |

---

## 10. Evaluation checklist

- [ ] Spatial-CV AUC and TSS for the EA-selected model vs each baseline (mean ± sd over seeds)
- [ ] Performance on the **East Africa hold-out** (the honest measure of transfer to new regions)
- [ ] Pareto front plot (AUC vs number of features)
- [ ] Convergence plot (best fitness vs evaluations) for EA, random search and Optuna
- [ ] Feature-importance table: EA frequency vs SHAP vs permutation importance
- [ ] China vs India: importance rankings side by side, cross-transfer AUC matrix
- [ ] Suitability, variety and MESS maps for candidate regions

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Too few India or variety-labelled records | Add digitized estate locations; fall back to species-level models; use class weights |
| EA too slow (each evaluation trains 5 models) | Fitness caching, parallel evaluation (`multiprocessing`/`joblib`), small population early on, subsample during early generations |
| EA overfits the CV folds | Nested CV and the untouched geographic hold-out |
| Cultivated tea reflects human choices, not only environment | Note in limitations; check that importances make agronomic sense (pH, frost, rainfall) |
| Coarse soil data (250 m) misses farm-level variation | Frame outputs as regional screening, not site recommendations |
| Climate change | *(Stretch)* Re-project with CMIP6 future bioclim layers from WorldClim |
