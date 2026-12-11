# Tea-EA: letting an evolutionary algorithm design a model of where tea can grow

**Joy Huang · DCS 340 (Digital and Computational Studies) · Bates College** · Project page: <https://joydhuang.github.io/tea-ea/>

Can soil and climate alone tell you where the tea plant (*Camellia sinensis*) will grow? And if
so, do the same conditions matter in **China** and **India**, the world's two biggest tea producers?

I combined about 1,500 tea records with global climate and soil maps. Instead of picking a machine
learning model by hand, I wrote an **evolutionary algorithm (EA)** called **NSGA-II** (Non-dominated Sorting Genetic
Algorithm II) that searches for the model
type, its settings and its input variables all at once, balancing *accuracy* against *simplicity*.
Then I used the chosen model to explain what matters for tea, compare China with India, and map
regions where tea could grow but isn't a major crop yet.

This README is written for someone who has taken **DCS 211 or DCS 229** (Python, pandas, basic
statistics) but **not** DCS 340. You don't need to know evolutionary algorithms or machine learning:
the [background section](#4-background-you-might-want-first) points to short videos, DataCamp
courses and readings for each new idea, and every code file explains itself in plain-language comments.

---

## Contents

1. [The story in one page](#1-the-story-in-one-page)
2. [Where to find things](#2-where-to-find-things)
3. [Tutorial: run it yourself](#3-tutorial-run-it-yourself)
4. [Background you might want first](#4-background-you-might-want-first)
5. [How the evolutionary algorithm works](#5-how-the-evolutionary-algorithm-works)
6. [Reflections: me, the class and the notebooks](#6-reflections-me-the-class-and-the-notebooks)
7. [Decisions I made (and why)](#7-decisions-i-made-and-why)
8. [Limitations](#8-limitations)
9. [AI assistance and packages](#9-ai-assistance-and-packages)
10. [References](#10-references)

---

## 1. The story in one page

**Why this question?** Tea matters culturally and economically, and climate change is shifting
where it can be grown. A recent review of machine learning in the tea industry
(Gao, Wang & Yu, 2025) describes a standard machine learning (ML) *pipeline*: data acquisition → feature engineering →
model development → optimisation → evaluation → deployment. It also names the field's biggest
barrier: limited, uneven data. This project follows that pipeline, and the "optimisation" step is
where the evolutionary algorithm comes in.

**The approach, as a pipeline**

| Stage | What I did | Notebook |
|---|---|---|
| Data acquisition | 4,767 tea records from GBIF (the Global Biodiversity Information Facility); 19 WorldClim climate layers; 9 SoilGrids soil layers; elevation | 01 |
| Cleaning | Dropped duplicates, botanic gardens, imprecise and suspicious coordinates; thinned to one record per 5 km → **1,585 records** | 01 |
| Feature engineering | 33 candidate predictors, including two from tea-growing rules of thumb (\|pH − 5\|, rain deficit); background points as stand-in "absences" | 02 |
| Fair evaluation | **Spatial** cross-validation (whole ~100 km blocks held out); East Africa never used for training at all | 02 |
| Optimisation | **NSGA-II** searches model type × settings × feature subset, vs four baselines on the same budget | 03 |
| Interpretation | EA selection frequency, SHAP (SHapley Additive exPlanations) and permutation importance | 04 |
| Comparison | Separate EAs for China and India; cross-transfer; niche overlap | 05 |
| "Deployment" | Suitability, variety and reliability (MESS: Multivariate Environmental Similarity Surface) maps for 11 candidate regions | 06 |

**What I found** (from the quick run: 60 model fits per method, 2 seeds)

1. **How you test matters more than which model you pick.** The same model scored an AUC of 0.90 with
   ordinary random cross-validation but **0.83** with spatial cross-validation (CV). AUC is the
   Area Under the ROC (Receiver Operating Characteristic) Curve: 0.5 means guessing, 1.0 means a
   perfect ranking of tea sites above non-tea sites. Random CV leaks
   information between neighbouring points.
2. **All search methods reached about the same accuracy** (spatial-CV AUC 0.821–0.827). What
   NSGA-II added was **simplicity**: its chosen model (LightGBM, a Light Gradient-Boosting Machine) uses **15 of 33** variables,
   against 26 for the accuracy-only genetic algorithm (GA) and 33 for grid search.
3. **The model found East Africa's tea regions without ever seeing them** (hold-out AUC **0.85**).
   But the simplest model did *not* transfer best: the all-variables grid-search model scored
   0.89. "Simpler generalises better" was not supported here.
4. **Temperature matters most** (shuffling the temperature variables drops AUC by 0.27, against
   0.12 for rainfall and 0.11 for soil), but soil pH and texture still earn a place.
5. **India's tea climate sits inside China's, not the other way round.** A China-trained model
   predicts India well (AUC 0.73); an India-trained model predicts China barely better than chance (0.52).
6. **Promising regions:** Laos, Myanmar's Shan State and the Colombian Andes have the largest
   suitable areas within conditions the model has seen.

---

## 2. Where to find things

```
tea-ea/
├── README.md               ← you are here
├── PLAN.md                 the original research plan (questions, design, timeline)
├── requirements.txt        Python packages
├── notebooks/              ★ START HERE: the story, step by step, with outputs saved
│   ├── 01_eda.ipynb                  the tea records: cleaning and maps
│   ├── 02_features.ipynb             predictors, background points, spatial CV
│   ├── 03_ea_model_selection.ipynb   NSGA-II vs baselines (the core experiment)
│   ├── 04_interpretation.ipynb       what matters: EA frequency, SHAP, permutation
│   ├── 05_china_vs_india.ipynb       China vs India
│   └── 06_maps.ipynb                 suitability maps for candidate regions
├── src/                    the reusable code the notebooks call
│   ├── config.py           ★ all settings in one place: folders, grid, hold-out, regions
│   ├── data/               download + clean: gbif, climate, soilgrids, boundaries, clean, grid
│   ├── features/           33 predictors, background points, point extraction
│   ├── models/             the 6 learners, spatial CV, final model wrapper
│   ├── ea/                 ★ genome, operators, fitness, NSGA-II, baselines, results
│   ├── interpret/          EA importance, SHAP, China-vs-India comparison
│   ├── mapping/            map projection, MESS, variety maps
│   └── plotting.py         shared figure style
├── scripts/
│   ├── build_data.py       downloads and builds the data (run once)
│   ├── run_experiments.py  runs every search method (writes results/runs/)
│   └── make_notebooks.py   generated the first bare notebooks (don't rerun: it overwrites the annotated ones)
├── tests/test_core.py      6 quick checks of the core pieces
├── results/                tables and figures produced by the notebooks
└── docs/                   the project web page (GitHub Pages), with the notebooks as HTML
```

**If you only have 10 minutes:** read section 1 above, then skim the 💭 *Reflection* cell at the
end of each notebook. **If you have an hour:** read the notebooks in order; each opens with
"📍 Where we are", the code files it uses, and links for any new concept.

**Reading the code.** Each `src/` file starts with a docstring saying what it does and why, with
links to the method's source. Comments explain the *reasoning* ("why thin the records?"), not
just what each line does. Good entry points: `src/ea/genome.py` (what a candidate solution is),
`src/ea/nsga2.py` (the algorithm), `src/models/spatial_cv.py` (fair testing).

---

## 3. Tutorial: run it yourself

You don't have to run anything to follow the project: the notebooks are saved with their outputs,
and you can read them on GitHub or on the [project page](https://joydhuang.github.io/tea-ea/).
To reproduce it:

**Step 0: set up** (Python 3.11+; commands for Windows PowerShell, macOS/Linux in comments)

```powershell
git clone https://github.com/joydhuang/tea-ea.git
cd tea-ea
python -m venv .venv                                   # macOS/Linux: python3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python -m pip ...
```

In VS Code, open the folder; `.vscode/settings.json` already points Python and Jupyter at `.venv`.
If VS Code offers to create another environment, decline it and choose `.venv`.

**Step 1: build the data** (~0.5 GB download the first time; ~10–20 min)

```powershell
.venv\Scripts\python scripts\build_data.py
```

It prints six stages: WorldClim → SoilGrids → country borders → GBIF → cleaning → background
points and folds. Each stage saves its output, so if your connection drops, just rerun it.

**Step 2: run the search experiments** (~15 min with `--quick`)

```powershell
.venv\Scripts\python scripts\run_experiments.py --quick
```

`--quick` = 60 model fits per method, population 12, 2 seeds, 3,000-row subsample. It's how the
results in this repo were made. For a stronger study use, e.g., `--budget 300 --pop 30 --seeds 0 1 2 3 4`
(several hours). Five or more seeds are needed before the Wilcoxon tests in notebook 03 can show significance.

**Step 3: run the notebooks in order, 01 → 06.** Each takes 1–5 minutes, except 06 (~5–10 min,
because it maps 11 regions). Notebooks 04–06 read the model that notebook 03 saves, so run 03 first.

**Step 4 (optional): check the code**

```powershell
.venv\Scripts\python -m pytest tests
```

**Things to try** (each notebook has more)
- Change `HOLDOUT_COUNTRIES` in `src/config.py` to hold out a different region.
- In notebook 03, change the knee rule's tolerance: `R.choose_final(..., tol=0)`.
- Run with `--gap` to add a third objective: make the model equally good in China and India.

---

## 4. Background you might want first

You know Python, pandas and basic statistics from DCS 211/229. These are the new ideas, in the
order you'll meet them, with the quickest way I found to learn each.

| Concept | Where it's used | Learn it from |
|---|---|---|
| Classification and logistic regression | the 6 learners (`src/models/registry.py`) | StatQuest: [Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8); DataCamp: [Machine Learning with scikit-learn](https://www.datacamp.com/courses/supervised-learning-with-scikit-learn) |
| Decision trees, random forests, gradient boosting | random forest and LightGBM learners | StatQuest: [Random Forests](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ), [Gradient Boost](https://www.youtube.com/watch?v=3CC4N4z3GJc); DataCamp: [Machine Learning with Tree-Based Models in Python](https://www.datacamp.com/courses/machine-learning-with-tree-based-models-in-python) |
| Hyperparameters and tuning | the 4 hyperparameter genes; grid/random/Bayesian search | DataCamp: [Hyperparameter Tuning in Python](https://www.datacamp.com/courses/hyperparameter-tuning-in-python); [Optuna tutorial](https://optuna.readthedocs.io/en/stable/tutorial/) |
| Cross-validation | every score in the project | StatQuest: [Cross Validation](https://www.youtube.com/watch?v=fSytzGwwBVw) |
| Spatial autocorrelation ("nearby things are alike") | why CV must be spatial | [Roberts et al. 2017](https://doi.org/10.1111/ecog.02881), sections 1–2 |
| ROC curves and AUC | the main accuracy measure | StatQuest: [ROC and AUC](https://www.youtube.com/watch?v=4jRBRDbJemM) |
| Species distribution models, presence/background data | the whole framing | [Elith & Leathwick 2009](https://doi.org/10.1146/annurev.ecolsys.110308.120159), a readable review |
| Rasters, coordinates, map projections | `src/data/` | DataCamp: [Working with Geospatial Data in Python](https://www.datacamp.com/courses/working-with-geospatial-data-in-python); [Rasterio quick start](https://rasterio.readthedocs.io/en/stable/quickstart.html) |
| Genetic algorithms: selection, crossover, mutation | `src/ea/` | Mitchell, *An Introduction to Genetic Algorithms* (1998), ch. 1; our DCS 340 GA notebooks |
| Multi-objective optimisation, Pareto fronts | NSGA-II | GeeksforGeeks: [NSGA-II explained](https://www.geeksforgeeks.org/deep-learning/non-dominated-sorting-genetic-algorithm-2-nsga-ii/); [Pareto efficiency](https://en.wikipedia.org/wiki/Pareto_efficiency) (the economics idea, same maths); [pymoo's NSGA-II page](https://pymoo.org/algorithms/moo/nsga2.html) |
| SHAP values | notebook 04, limiting-factor maps | [SHAP intro](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html); Molnar, [*Interpretable ML*, SHAP chapter](https://christophm.github.io/interpretable-ml-book/shap.html) |
| PCA (principal component analysis) | niche overlap, notebook 05 | StatQuest: [PCA step by step](https://www.youtube.com/watch?v=FgakZw6K1QQ) |
| Permutation tests, Wilcoxon, Mann-Whitney | notebooks 03 and 05 | DataCamp: [Statistical Thinking in Python (Part 2)](https://www.datacamp.com/courses/statistical-thinking-in-python-part-2) |

**Maths refreshers.** Logarithmic scales (hyperparameters are searched as powers of ten):
[Khan Academy, logarithms](https://www.khanacademy.org/math/algebra2/x2ec2f6f830c9fb89:logs).
Distance on a sphere (`haversine_km` in `src/data/clean.py`):
[haversine formula](https://en.wikipedia.org/wiki/Haversine_formula). Correlation and the
variance inflation factor: [Statology on VIF](https://www.statology.org/how-to-calculate-vif-in-python/).

---

## 5. How the evolutionary algorithm works

**A genome is one complete modelling decision.**

```
[ learner | hp1 hp2 hp3 hp4 | f1 f2 f3 ... f33 ]
   0-5      4 numbers 0-1     33 on/off switches
   e.g. 2 = LightGBM   → decoded to learning rate, depth, ...   → which variables it may use
```

**Fitness** = the model's mean AUC over 5 spatial-CV folds, plus how many features it uses
(`src/ea/fitness.py`). Repeats are cached, so a model is never fitted twice.

**One generation of NSGA-II** (`src/ea/nsga2.py`; for a diagram-heavy walkthrough see
[GeeksforGeeks on NSGA-II](https://www.geeksforgeeks.org/deep-learning/non-dominated-sorting-genetic-algorithm-2-nsga-ii/)):

1. **Selection.** Pick two genomes at random; the one on a better Pareto front wins (a *tournament*).
2. **Crossover.** Mix two parents: each feature switch comes from one parent or the other; if both
   parents use the same learner, their settings are blended (simulated binary crossover, SBX). If the learners differ, each
   child keeps one parent's learner *with* its settings, because "gene 1" means different things
   for different learners (`src/ea/operators.py`).
3. **Mutation.** Flip about one feature switch; nudge one setting; with 5% chance, switch learner.
4. **Survival.** Pool parents and children, sort them into Pareto fronts, keep the best fronts, and
   within a front prefer genomes in emptier regions (*crowding distance*). The population therefore
   spreads along the whole accuracy-vs-simplicity curve.

**Choosing one model.** From the final Pareto front I take the *knee*: the simplest model within
0.005 AUC of the best (`choose_final` in `src/ea/results.py`).

**The fair race.** Every method gets exactly the same number of *unique* model fits:

| Method | Idea | Searches features? |
|---|---|---|
| NSGA-II | evolution with two objectives | yes |
| GA (AUC only) | same code, one objective | yes |
| Random search | random genomes | yes |
| Grid search | low/mid/high for each setting | no, uses all 33 (2³³ subsets is too many for a grid) |
| Optuna TPE | Bayesian optimisation with a Tree-structured Parzen Estimator (TPE) | yes |
| Default random forest | no search at all | no |

---

## 6. Reflections: me, the class and the notebooks

Each notebook ends with a 💭 *Reflection* cell. These are the threads that run through all of them.

**Building the objective is part of the optimisation.** In DCS 340 our early optimisation demos
(bisection, gradient ascent, random restarts on a 3-D landscape) handed us the function to
maximise. Here I had to *construct* it, and notebook 02 shows how easily it can lie: random CV
reported 0.90, spatial CV 0.83. An EA is very good at exploiting whatever you reward, so a leaky
fitness function would have produced a confident, wrong answer. That changed how I think about our
GA exercises: the fitness function *is* the problem statement.

**Equal effort before comparisons.** Class discussions kept coming back to whether an algorithm
really beats a simpler one, or just got more tries. That's why the code counts *unique* model
fits, caches repeats and gives every method the same budget. Under those rules the honest
headline is modest: NSGA-II wasn't more accurate. It was **simpler at equal accuracy**, and the
reason is visible in its population's feature count shrinking over the generations (notebook 03).

**Diversity has to be protected.** NSGA-II's crowding distance reminded me of NEAT's speciation
from our neural-networks unit: both stop the population collapsing onto one early winner. Without
it, the front would bunch up around large, accurate models and never explore the simple end.

**A result that didn't go my way.** I expected the simplest model to transfer best to East Africa.
It didn't (0.85 vs 0.89 for the all-features model). One region and two seeds can't settle it, but
it's the kind of result I'd want to know about, so it stays in.

**Importance is a question about a model.** Three importance measures told partly different
stories (notebook 04). The EA often swaps one temperature variable for an almost identical one,
so "how often the search kept it" spreads across substitutes, while SHAP describes the one model
I fitted. Pareto thinking from economics helped here: there isn't one "best" model or one "most
important" variable, only trade-offs you choose between.

**Data limits shape conclusions.** Gao, Wang & Yu (2025) list limited data as the main barrier to ML
in tea. I felt it directly: India has about 50 usable records against China's 373, and variety
labels are mostly regional guesses, which makes the variety model look suspiciously perfect
(AUC 0.99, notebook 06). More field data would help this project more than a cleverer optimiser.

Thanks to Professor Carrie and my DCS 340 classmates for the discussions and feedback that shaped
these choices.

---

## 7. Decisions I made (and why)

- **Resolution.** WorldClim 5′ (~9 km) and SoilGrids' official 5 km aggregates instead of 30″ and
  250 m, which would be ~10 GB of downloads. Outputs are regional screening, which the plan
  already recommends. `src/config.py` holds the grid; finer data can be swapped in.
- **SoilGrids access.** The REST point API (application programming interface) is rate-limited (~5 requests/min), so bulk values come
  from the GeoTIFFs at `files.isric.org`; `soilgrids.point_query` is kept for spot checks.
- **Frost.** `frost_months` = months with WorldClim mean minimum temperature below 0 °C.
- **Year filter: 1900, not 1970.** 990 of China's 1,406 GBIF records are pre-1970 herbarium
  specimens, and tea-growing areas are stable over decades. With 1970, China keeps 145 thinned
  records; with 1900, 373. India has only ~50 either way, so India-only results are indicative.
- **NSGA-II written from scratch** (`src/ea/nsga2.py`) instead of using DEAP or pymoo, because the
  mixed genome needs custom operators (learner-aware crossover, learner-switch mutation), and
  writing it made the algorithm something I could explain line by line.
- **Equal budgets.** Methods are compared on the same number of *unique* model evaluations;
  cached duplicates are free.
- **Background points** 10–300 km from any record, in the same countries: near enough to be
  realistic alternatives, far enough not to duplicate presences.
- **Variety model.** A separate model of P(*assamica* | environment) trained on labelled plus
  proxy-labelled records, applied only where the species model predicts suitability.
- **Quick mode** is what produced the results in `results/`. It's a fast configuration, not a final one.
- **Hold-out.** Kenya, Rwanda, Malawi, Uganda and Tanzania are excluded from all training and model selection.

---

## 8. Limitations

- **Small, uneven samples:** 2 seeds and 60 fits per method in the quick run; ~50 Indian records.
- **Presence-only data:** background points are not true absences; a place without records may
  simply be unsurveyed.
- **Proxy variety labels** cause geographic leakage in the variety model.
- **Coarse grids:** 5′ climate and 5 km soil are for regional screening, not choosing a field.
- **Environment isn't everything:** where tea is actually grown also reflects history, markets,
  labour and land rights, none of which are in the model.

---

## 9. AI assistance and packages

**AI assistance.** I used **Claude Code (Anthropic's Claude)** as a coding assistant throughout:
to turn my research plan (`PLAN.md`) into the Python package and notebooks, debug problems
(a scikit-learn 1.10 API change, Windows file-encoding errors, data-download issues), speed up the
experiments, and draft the plain-language comments, notebook annotations and this README. I
directed the work, made the research decisions recorded in section 7 (for example the 1900 year
filter and the quick-mode settings), ran everything, and checked the outputs. The interpretations
and reflections are mine. An automated check confirmed that adding comments did not change any code.

**Main packages**

| Package | Used for |
|---|---|
| [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) | tables and arrays |
| [scikit-learn](https://scikit-learn.org/) | learners, cross-validation, metrics, PCA |
| [LightGBM](https://lightgbm.readthedocs.io/) | gradient-boosted trees (the chosen model) |
| [Optuna](https://optuna.org/) | Bayesian-optimisation baseline (TPE) |
| [SHAP](https://shap.readthedocs.io/) | explaining predictions |
| [rasterio](https://rasterio.readthedocs.io/), [pyshp](https://github.com/GeospatialPython/pyshp) | reading and writing maps |
| [SciPy](https://scipy.org/) | statistical tests, kernel density |
| [joblib](https://joblib.readthedocs.io/) | fitting models in parallel |
| [matplotlib](https://matplotlib.org/) | figures |
| [requests](https://requests.readthedocs.io/), [tqdm](https://tqdm.github.io/) | downloads, progress bars |

---

## 10. References

**Tea and machine learning**
- Gao, F., Wang, S. & Yu, X. (2025). Machine learning in tea industry: data-driven approaches for
  quality and sustainability. *Beverage Plant Research* 5: e030.
  <https://doi.org/10.48130/bpr-0025-0016> ([article](https://www.maxapress.com/article/id/68ed9cb5fa6c58021e0ef1a1))

**Data**
- GBIF.org. *Camellia sinensis* occurrence records, via the GBIF occurrence API (taxon key 3189635). <https://www.gbif.org/species/3189635>
- Fick, S. E. & Hijmans, R. J. (2017). WorldClim 2. *International Journal of Climatology* 37: 4302–4315. <https://doi.org/10.1002/joc.5086>
- Poggio, L. et al. (2021). SoilGrids 2.0. *SOIL* 7: 217–240. <https://doi.org/10.5194/soil-7-217-2021>
- Natural Earth, 1:50m admin-0 countries. <https://www.naturalearthdata.com>

**Species distribution modelling**
- Elith, J. & Leathwick, J. R. (2009). Species distribution models. *Annual Review of Ecology, Evolution, and Systematics* 40: 677–697. <https://doi.org/10.1146/annurev.ecolsys.110308.120159>
- Phillips, S. J., Anderson, R. P. & Schapire, R. E. (2006). Maximum entropy modeling of species geographic distributions. *Ecological Modelling* 190: 231–259. <https://doi.org/10.1016/j.ecolmodel.2005.03.026>
- Fithian, W. & Hastie, T. (2013). Finite-sample equivalence in statistical models for presence-only data. *Annals of Applied Statistics* 7: 1917–1939. <https://doi.org/10.1214/13-AOAS667>
- Barbet-Massin, M. et al. (2012). Selecting pseudo-absences for species distribution models. *Methods in Ecology and Evolution* 3: 327–338. <https://doi.org/10.1111/j.2041-210X.2011.00172.x>
- Aiello-Lammens, M. E. et al. (2015). spThin: spatial thinning of species occurrence records. *Ecography* 38: 541–545. <https://doi.org/10.1111/ecog.01132>
- Zizka, A. et al. (2019). CoordinateCleaner. *Methods in Ecology and Evolution* 10: 744–751. <https://doi.org/10.1111/2041-210X.13152>
- Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40: 913–929. <https://doi.org/10.1111/ecog.02881>
- Valavi, R. et al. (2019). blockCV. *Methods in Ecology and Evolution* 10: 225–232. <https://doi.org/10.1111/2041-210X.13107>
- Allouche, O., Tsoar, A. & Kadmon, R. (2006). Assessing the accuracy of species distribution models (true skill statistic, TSS). *Journal of Applied Ecology* 43: 1223–1232. <https://doi.org/10.1111/j.1365-2664.2006.01214.x>
- Elith, J., Kearney, M. & Phillips, S. (2010). The art of modelling range-shifting species (MESS). *Methods in Ecology and Evolution* 1: 330–342. <https://doi.org/10.1111/j.2041-210X.2010.00036.x>
- Broennimann, O. et al. (2012). Measuring ecological niche overlap from occurrence and spatial environmental data. *Global Ecology and Biogeography* 21: 481–497. <https://doi.org/10.1111/j.1466-8238.2011.00698.x>

**Evolutionary computation and machine learning**
- Deb, K., Pratap, A., Agarwal, S. & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation* 6: 182–197. <https://doi.org/10.1109/4235.996017>
- Deb, K. & Agrawal, R. B. (1995). Simulated binary crossover for continuous search space. *Complex Systems* 9: 115–148.
- GeeksforGeeks. Non-dominated Sorting Genetic Algorithm 2 (NSGA-II). <https://www.geeksforgeeks.org/deep-learning/non-dominated-sorting-genetic-algorithm-2-nsga-ii/>
- Mitchell, M. (1998). *An Introduction to Genetic Algorithms*. MIT Press.
- Bergstra, J., Bardenet, R., Bengio, Y. & Kégl, B. (2011). Algorithms for hyper-parameter optimization (TPE). *NeurIPS* 24.
- Akiba, T. et al. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD*. <https://arxiv.org/abs/1907.10902>
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* 30.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). *NeurIPS* 30. <https://arxiv.org/abs/1705.07874>
- Molnar, C. *Interpretable Machine Learning*. <https://christophm.github.io/interpretable-ml-book/>

**Course**
- DCS 340, Bates College: class discussions with Professor Carrie and classmates; course GA and
  optimisation notebooks.
