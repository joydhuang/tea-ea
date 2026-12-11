"""Generate notebooks/01..06 from the cell sources below (keeps notebooks reviewable in git).

NOTE: this script produced the *first* versions of the notebooks. The notebooks in notebooks/
have since been annotated by hand (story, concepts, resources, reflections), so they are now
the source of truth. Running this script OVERWRITES them with the bare versions below, without
outputs. You don't need it to use the project: just open and run the notebooks.
"""
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.config import *
from src import plotting as P
P.use()
pd.set_option("display.precision", 3, "display.width", 140)'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {}

# --------------------------------------------------------------------------- 01
NOTEBOOKS["01_eda.ipynb"] = [
    md("""# 01 · Occurrence data and exploratory maps
**Plan §3–4, Phase 1.** GBIF records of *Camellia sinensis* are downloaded, cleaned (coordinate
uncertainty < 5 km, year ≥ 1970, no fossil or botanic-garden specimens, no country centroids,
no flagged coordinates), deduplicated and thinned to one record per 5 km cell.
Re-build everything from scratch with `python scripts/build_data.py`."""),
    code(SETUP),
    code('''from src.data import gbif, clean, boundaries
from src.mapping.variety_map import draw_borders
raw = gbif.download()
occ = pd.read_parquet(DATA_PROC / "occurrences.parquet")
log = pd.read_csv(DATA_PROC / "cleaning_log.csv")
log'''),
    md("## Records per country and variety labels"),
    code('''tab = pd.DataFrame({
    "raw": raw.countryCode.value_counts(),
    "clean": occ.country.value_counts(),
    "labelled assamica": occ[occ.variety == "assamica"].country.value_counts(),
    "labelled sinensis": occ[occ.variety == "sinensis"].country.value_counts(),
}).fillna(0).astype(int).sort_values("clean", ascending=False)
tab.head(15)'''),
    code('''pd.crosstab(occ.variety_model.fillna("unlabelled"), occ.variety_source, margins=True)'''),
    md("""**Variety labels are sparse.** The species-level model uses every record; the variety model
uses GBIF labels plus *proxy* labels from regions where one variety dominates (sinensis: Zhejiang,
Fujian, Anhui, Jiangsu, Jiangxi, Hubei, Henan, Shandong, Shaanxi, Japan, Korea, Georgia, Turkey,
Iran, Darjeeling; assamica: Assam, Meghalaya, Tripura). This is an assumption, stated openly."""),
    code('''fig, ax = plt.subplots(figsize=(11, 5.2))
draw_borders(ax, (-180, -60, 180, 75), lw=0.25, color="0.6")
oth = occ[~occ.country.isin(["CN", "IN"]) & ~occ.country.isin(HOLDOUT_COUNTRIES)]
ax.scatter(oth.lon, oth.lat, s=4, c=P.INK2, label=f"other countries (n={len(oth)})", zorder=3)
for c, lab in [("CN", "China"), ("IN", "India")]:
    d = occ[occ.country == c]
    ax.scatter(d.lon, d.lat, s=6, c=P.COUNTRY_COLORS[c], label=f"{lab} (n={len(d)})", zorder=4)
ho = occ[occ.country.isin(HOLDOUT_COUNTRIES)]
ax.scatter(ho.lon, ho.lat, s=14, marker="^", c=P.SERIES[2], label=f"East Africa hold-out (n={len(ho)})", zorder=5)
ax.set_title("Cleaned and thinned Camellia sinensis records (GBIF)")
ax.legend(loc="lower left", markerscale=2); P.no_grid(ax)
fig.savefig(FIGURES / "01_occurrences_world.png")'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, c, bbox in [(axes[0], "CN", (97, 18, 123, 36)), (axes[1], "IN", (72, 7, 97, 30))]:
    draw_borders(ax, bbox, lw=0.4)
    d = occ[occ.country == c]
    for v, col in [(None, P.INK2), ("sinensis", "#2a9d8f"), ("assamica", "#e76f51")]:
        s = d[d.variety_model.isna()] if v is None else d[d.variety_model == v]
        ax.scatter(s.lon, s.lat, s=8, c=col, label=f"{v or 'unlabelled'} ({len(s)})", zorder=3)
    ax.set_title({"CN": "China", "IN": "India"}[c] + ": records by (proxy) variety")
    ax.legend(loc="lower right"); P.no_grid(ax)
fig.savefig(FIGURES / "01_occurrences_cn_in.png")'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
occ.year.dropna().astype(int).plot.hist(bins=40, ax=axes[0], color=P.SERIES[0])
axes[0].set_title("Record year"); axes[0].set_xlabel("year")
occ.basisOfRecord.value_counts().plot.barh(ax=axes[1], color=P.SERIES[0])
axes[1].set_title("Basis of record"); axes[1].invert_yaxis()'''),
]

# --------------------------------------------------------------------------- 02
NOTEBOOKS["02_features.ipynb"] = [
    md("""# 02 · Predictors, pseudo-absences and spatial CV folds
**Plan §4, Phases 2–3.** 33 candidate predictors per point: WorldClim BIO1–19, nine SoilGrids
properties (0–30 cm depth-weighted mean), elevation, slope, months with frost and two
agronomy-derived features (|pH − 5| and rain deficit below 1,200 mm). Background points are
sampled in the same countries at 5× the presences, 10–300 km from any presence. Spatial
CV uses 1° (~100 km) blocks assigned to 5 folds. East Africa (Kenya, Rwanda, Malawi, Uganda,
Tanzania) is held out entirely."""),
    code(SETUP),
    code('''from src.features.engineer import FEATURES, LABELS, GROUP_OF, collinearity
from src.mapping.variety_map import draw_borders
df = pd.read_parquet(DATA_PROC / "dataset.parquet")
print(df.groupby(["split", "y"]).size().unstack().rename(columns={0: "background", 1: "presence"}))
pd.DataFrame({"label": LABELS, "group": GROUP_OF}).loc[FEATURES]'''),
    md("## Presence vs background: which variables separate them?"),
    code('''tr = df[df.split == "train"]
key = ["bio1", "bio6", "bio12", "bio15", "frost_months", "soil_ph", "soil_soc", "elev"]
fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
for ax, f in zip(axes.ravel(), key):
    lo, hi = tr[f].quantile([0.005, 0.995])
    bins = np.linspace(lo, hi, 40)
    ax.hist(tr.loc[tr.y == 0, f], bins, density=True, color=P.INK2, alpha=0.45, label="background")
    ax.hist(tr.loc[tr.y == 1, f], bins, density=True, color=P.SERIES[2], alpha=0.75, label="presence")
    ax.set_title(LABELS[f], fontsize=9)
axes[0, 0].legend()
fig.tight_layout(); fig.savefig(FIGURES / "02_presence_vs_background.png")'''),
    md("## Collinearity (|r| > 0.8) and VIF — reported, pruning is left to the EA"),
    code('''pairs, vif = collinearity(tr)
print(f"{len(pairs)} pairs with |r| > 0.8")
display(pairs.head(15))
vif.round(1).to_frame("VIF").T'''),
    code('''C = tr[FEATURES].corr()
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(C, cmap=P.DIV_CMAP, vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90); ax.set_yticks(range(len(FEATURES)), FEATURES)
plt.colorbar(im, shrink=0.7, label="Pearson r"); P.no_grid(ax)
ax.set_title("Correlation among candidate predictors (training points)")
fig.savefig(FIGURES / "02_correlation.png")'''),
    md("## Spatial block folds"),
    code('''fig, ax = plt.subplots(figsize=(11, 5))
draw_borders(ax, (60, 0, 145, 50), lw=0.3, color="0.6")
for k in range(5):
    d = tr[tr.fold == k]
    ax.scatter(d.lon, d.lat, s=2, color=P.SERIES[k], label=f"fold {k} ({int(d.y.sum())} pres / {len(d)})")
ax.legend(markerscale=5, loc="lower left"); ax.set_title("Spatial CV: ~100 km blocks assigned to 5 folds (Asia shown)")
P.no_grid(ax); fig.savefig(FIGURES / "02_folds.png")
tr.groupby("fold").y.agg(["size", "sum"]).rename(columns={"size": "points", "sum": "presences"}).T'''),
    md("""## Why spatial CV matters
Same model, same data: random K-fold vs spatial block K-fold."""),
    code('''from sklearn.model_selection import StratifiedKFold
from src.ea.fitness import cv_predict
from src.models.registry import LEARNERS
X, y = tr[FEATURES].to_numpy(np.float32), tr.y.values
rf, hp = LEARNERS.index("random_forest"), np.array([0.15, 1.0, 0.0, 0.1])
rand_folds = np.zeros(len(y), int)
for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
    rand_folds[te] = k
_, a_rand = cv_predict(rf, hp, X, y, rand_folds)
_, a_spat = cv_predict(rf, hp, X, y, tr.fold.values)
pd.DataFrame({"random CV AUC": [np.mean(a_rand)], "spatial CV AUC": [np.mean(a_spat)]})'''),
]

# --------------------------------------------------------------------------- 03
NOTEBOOKS["03_ea_model_selection.ipynb"] = [
    md("""# 03 · Evolutionary model selection vs baselines
**Plan §5.** Genome = `[learner | 4 hyperparameter genes | 33-bit feature mask]`; fitness =
(maximize mean spatial-CV AUC, minimize number of features) with NSGA-II. Baselines run on the
**same budget of unique model evaluations**: single-objective GA, random search, grid search
(all features) and Optuna TPE, plus scikit-learn's default Random Forest.

Runs are produced by `python scripts/run_experiments.py` (see its `--budget/--pop/--seeds`)
and loaded here."""),
    code(SETUP),
    code('''from src.ea import results as R
from src.ea.baselines import convergence, wilcoxon_table
from src.features.engineer import FEATURES, LABELS
h = R.load_histories("global")
n_feat = len(FEATURES)
default_rf = json.loads((RESULTS / "runs/global/default_rf.json").read_text())
print(h.groupby("method").seed.nunique().rename("seeds").to_frame().join(h.groupby("method").size().rename("total evals")))
print(f"Default RF, all {n_feat} features: spatial-CV AUC {default_rf['auc']:.4f}, TSS {default_rf['tss']:.3f}")'''),
    md("## Results table (mean ± sd over seeds)"),
    code('''S = R.summary(h, n_feat)
agg = S.groupby("method").agg(best_auc=("best_auc", "mean"), best_auc_sd=("best_auc", "std"),
                              tss=("tss_at_best", "mean"), n_features=("n_features_at_best", "mean"),
                              hypervolume=("hypervolume", "mean"), hv_sd=("hypervolume", "std"),
                              evals=("evals", "mean"))
agg.loc["Default RF (all features)"] = [default_rf["auc"], 0, default_rf["tss"], n_feat, np.nan, np.nan, 1]
agg.sort_values("best_auc", ascending=False).to_csv(RESULTS / "method_comparison.csv")
agg.sort_values("best_auc", ascending=False)'''),
    code('''pd.concat([wilcoxon_table(S, "best_auc"), wilcoxon_table(S, "hypervolume")])'''),
    md("""With few seeds the Wilcoxon test cannot reach p < 0.05 (the smallest attainable one-sided p
with n = 3 is 0.125); `wins` counts the seeds where NSGA-II beat the other method. Increase
`--seeds` to 5–10 for the final report."""),
    md("## Convergence: best spatial-CV AUC vs number of evaluations"),
    code('''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for m, g in h.groupby("method"):
    curves = []
    for s, gs in g.groupby("seed"):
        c = convergence(gs.to_dict("records")).set_index("eval").best_auc
        curves.append(c.reindex(range(1, int(h["eval"].max()) + 1)).ffill())
    C = pd.concat(curves, axis=1)
    x = C.index.values
    axes[0].plot(x, C.mean(1), color=P.METHOD_COLORS[m], label=m)
    axes[0].fill_between(x, C.min(1), C.max(1), color=P.METHOD_COLORS[m], alpha=0.12, lw=0)
axes[0].axhline(default_rf["auc"], color=P.INK2, ls="--", lw=1)
axes[0].text(5, default_rf["auc"], "default RF", color=P.INK2, va="bottom")
axes[0].set(xlabel="unique model evaluations", ylabel="best mean spatial-CV AUC",
            title="Convergence (line = mean, band = range over seeds)")
lo = h.groupby(["method", "seed"]).auc.max().min() - 0.02
axes[0].set_ylim(lo, None); axes[0].legend()
for m in ["NSGA-II", "GA (AUC only)"]:
    for s in sorted(h.seed.unique()):
        f = RESULTS / "runs/global" / f"{m.replace(' ', '_').replace('(', '').replace(')', '')}_seed{s}_log.csv"
        if f.exists():
            L = pd.read_csv(f)
            axes[1].plot(L.n_evals, L.mean_n_features, color=P.METHOD_COLORS[m], alpha=0.8,
                         label=m if s == 0 else None)
axes[1].set(xlabel="unique model evaluations", ylabel="mean # features in population",
            title="Population feature count (NSGA-II prunes, GA does not)")
axes[1].legend(); fig.tight_layout(); fig.savefig(FIGURES / "03_convergence.png")'''),
    md("## Pareto fronts: AUC vs number of features"),
    code('''fig, ax = plt.subplots(figsize=(8, 5))
for m, g in h.groupby("method"):
    pf = R.pareto_rows(g)
    ax.step(pf.n_features, pf.auc, where="post", color=P.METHOD_COLORS[m], label=m)
    ax.scatter(pf.n_features, pf.auc, s=18, color=P.METHOD_COLORS[m], edgecolor="white", lw=1, zorder=3)
final = R.choose_final(h[h.method == "NSGA-II"])
ax.scatter([final.n_features], [final.auc], s=140, facecolor="none", edgecolor=P.INK, lw=1.5, zorder=4)
ax.annotate(f"chosen: {final.learner}, {final.n_features} features", (final.n_features, final.auc),
            xytext=(12, -22), textcoords="offset points", color=P.INK)
ax.set(xlabel="number of features", ylabel="mean spatial-CV AUC",
       title="Pareto fronts of all models evaluated (pooled over seeds)")
ax.set_ylim(max(0.5, h.auc.quantile(0.2)), None); ax.legend(loc="lower right")
fig.savefig(FIGURES / "03_pareto.png")
R.pareto_rows(h[h.method == "NSGA-II"])[["n_features", "auc", "tss", "learner", "auc_CN", "auc_IN"]]'''),
    md("""## The chosen model
Knee rule: the simplest NSGA-II Pareto model whose AUC is within 0.005 of the best NSGA-II AUC."""),
    code('''from src.ea.genome import Genome
from src.models.final import save_genome
g_final = R.genome_of(final)
print(g_final.describe(FEATURES))
print({k: round(final[k], 4) for k in ["auc", "auc_sd", "tss", "auc_CN", "auc_IN"]})
save_genome(g_final, RESULTS / "final_genome.json", {"auc": final.auc, "tss": final.tss})
learners = h[h.method == "NSGA-II"].groupby("learner").auc.agg(["count", "max", "median"])
learners.sort_values("max", ascending=False)'''),
    md("""## Honest test: the untouched East Africa hold-out (Plan §5.5)
CV AUC is optimistic after hundreds of evaluations. Every method's best model (and the chosen
NSGA-II knee model) is refit on all training data and scored on Kenya/Rwanda/Malawi/Uganda/Tanzania."""),
    code('''from src.models.final import FittedModel
df = pd.read_parquet(DATA_PROC / "dataset.parquet")
train, hold = df[df.split == "train"], df[df.split == "holdout"]
print(f"hold-out: {int(hold.y.sum())} presences, {int((hold.y == 0).sum())} background")
from sklearn.metrics import roc_auc_score
from src.ea.fitness import max_tss
rows = []
cands = {"NSGA-II (chosen knee)": final}
for m, g in h.groupby("method"):
    cands[f"{m} (best CV AUC)"] = g.loc[g.auc.idxmax()]
for name, row in cands.items():
    fm = FittedModel(R.genome_of(row), FEATURES).fit(train, train.y.values)
    s = fm.predict(hold)
    rows.append({"model": name, "learner": row.learner, "n_features": row.n_features, "cv_auc": row.auc,
                 "holdout_auc": roc_auc_score(hold.y, s), "holdout_tss": max_tss(hold.y.values, s)[0]})
from src.ea.genome import Genome
from src.models.registry import LEARNERS
n = len(FEATURES)
g_rf = Genome(LEARNERS.index("random_forest"), np.array([(100-50)/350, 1.0, 0.0, (np.sqrt(n)/n-0.1)/0.9]), np.ones(n, bool))
s = FittedModel(g_rf, FEATURES).fit(train, train.y.values).predict(hold)
rows.append({"model": "Default RF (all features)", "learner": "random_forest", "n_features": n,
             "cv_auc": default_rf["auc"], "holdout_auc": roc_auc_score(hold.y, s), "holdout_tss": max_tss(hold.y.values, s)[0]})
HO = pd.DataFrame(rows).sort_values("holdout_auc", ascending=False)
HO.to_csv(RESULTS / "holdout_east_africa.csv", index=False); HO'''),
]

# --------------------------------------------------------------------------- 04
NOTEBOOKS["04_interpretation.ipynb"] = [
    md("""# 04 · What matters for tea? EA frequency, SHAP and permutation importance
**Plan §6.1–6.3.** Three independent views of importance for the chosen model:
1. **EA-derived:** how often each feature is kept by the final NSGA-II Pareto sets (pooled over seeds)
   and by every evaluated model within 0.01 AUC of the best;
2. **SHAP** values of the chosen model (global importance + dependence plots);
3. **Permutation importance**, single features and grouped into soil / temperature / precipitation / topography."""),
    code(SETUP),
    code('''from src.ea import results as R, nsga2
from src.ea.genome import Genome
from src.features.engineer import FEATURES, LABELS, GROUP_OF
from src.interpret import ea_importance, shap_analysis
from src.models.final import FittedModel, load_genome
df = pd.read_parquet(DATA_PROC / "dataset.parquet")
train = df[df.split == "train"].reset_index(drop=True)
h = R.load_histories("global")
g_final = load_genome(RESULTS / "final_genome.json")
fm = FittedModel(g_final, FEATURES).fit(train, train.y.values, folds=train.fold.values)
fm.describe()'''),
    md("## 1 · EA-derived importance"),
    code('''pareto_sets = []
for s in sorted(h[h.method == "NSGA-II"].seed.unique()):
    pop = [Genome.from_dict(p) for p in R.load_population("global", "NSGA-II", s)]
    for p, raw in zip(pop, R.load_population("global", "NSGA-II", s)):
        p.fitness = {**raw["fitness"], "n_features": p.n_features}
    pareto_sets += nsga2.pareto_front(pop)
freq_pareto = ea_importance.selection_frequency(pareto_sets, FEATURES)
freq_top = ea_importance.top_models_frequency(h[h.method == "NSGA-II"], FEATURES, 0.01)
print(f"{len(pareto_sets)} Pareto models pooled over seeds")'''),
    md("## 2 · SHAP"),
    code('''sv = shap_analysis.shap_values(fm, train, n_explain=500)
shap_imp = shap_analysis.global_importance(sv)
perm = shap_analysis.grouped_permutation_importance(fm, train, train.y.values, n_repeats=3)
perm_feat = perm[perm.kind == "feature"].set_index("name").auc_drop
imp = pd.DataFrame({"EA freq (Pareto)": freq_pareto, "EA freq (top models)": freq_top,
                    "mean |SHAP|": shap_imp, "permutation ΔAUC": perm_feat})
imp["group"] = imp.index.map(GROUP_OF); imp["label"] = imp.index.map(LABELS)
imp = imp.sort_values("EA freq (Pareto)", ascending=False)
imp.to_csv(RESULTS / "importance_table.csv"); imp.head(20)'''),
    code('''top = shap_imp.index[:12][::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.3]})
axes[0].barh([LABELS[f] for f in top], shap_imp[top], color=[P.GROUP_COLORS[GROUP_OF[f]] for f in top], height=0.6)
axes[0].set(title="Mean |SHAP| (chosen model)", xlabel="mean |SHAP| on probability scale")
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color=c, label=g) for g, c in P.GROUP_COLORS.items()], loc="lower right")
ftop = freq_pareto.index[:18][::-1]
axes[1].barh([LABELS[f] for f in ftop], freq_pareto[ftop], color=[P.GROUP_COLORS[GROUP_OF[f]] for f in ftop], height=0.6)
axes[1].set(title="EA selection frequency across Pareto sets", xlabel="fraction of Pareto models using the feature", xlim=(0, 1))
fig.tight_layout(); fig.savefig(FIGURES / "04_importance.png")'''),
    md("### Dependence plots: how suitability responds to the top variables"),
    code('''Xe = train.loc[sv.index]
feats = list(shap_imp.index[:6])
for f in ["soil_ph", "bio6"]:
    if f in fm.features and f not in feats:
        feats[-1] = f
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, f in zip(axes.ravel(), feats):
    sc = ax.scatter(Xe[f], sv[f], c=Xe.y, cmap=P.DIV_CMAP, s=6, alpha=0.6, vmin=-0.5, vmax=1.5)
    ax.axhline(0, color=P.AXIS, lw=1)
    ax.set(xlabel=LABELS[f], ylabel="SHAP value")
axes[0, 0].set_title("red = presence, blue = background", loc="left", fontsize=9, color=P.INK2)
fig.suptitle("SHAP dependence of the chosen model", fontweight="bold")
fig.tight_layout(); fig.savefig(FIGURES / "04_shap_dependence.png")'''),
    md("## 3 · Grouped permutation importance"),
    code('''g = perm[perm.kind == "group"].sort_values("auc_drop")
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(g.name, g.auc_drop, xerr=g.sd, color=[P.GROUP_COLORS.get(n, P.INK2) for n in g.name], height=0.55)
for y_, (v, k) in enumerate(zip(g.auc_drop, g.n_features)):
    ax.text(v, y_, f"  {v:.3f} ({k} vars)", va="center", color=P.INK2)
ax.set(title="Drop in AUC when a whole group is permuted", xlabel="ΔAUC (training data)")
fig.savefig(FIGURES / "04_group_permutation.png"); g'''),
    md("## Agreement between the three importance measures (Spearman ρ)"),
    code('''imp.drop(columns=["group", "label"]).corr(method="spearman").round(2)'''),
]

# --------------------------------------------------------------------------- 05
NOTEBOOKS["05_china_vs_india.ipynb"] = [
    md("""# 05 · China vs India: are the important factors the same?
**Plan §6.4.**
- The EA is run **separately** on China-only and India-only data (own background, own spatial folds);
- chosen features, learners and SHAP rankings are compared;
- **cross-transfer:** train on one country, predict the other;
- **niche overlap** in environmental (PCA) space with Schoener's *D* and an equivalency test.

**Hypotheses.** India (Assam, largely *assamica*) — heat and humidity: high minimum temperatures,
monsoon rainfall, low temperature seasonality, acidic alluvial soils. China (largely *sinensis*) —
tolerates cooler, more seasonal climates; elevation and coldest-month temperature matter more;
soil pH and organic carbon may dominate in the hilly southeast."""),
    code(SETUP),
    code('''from src.ea import results as R
from src.features.engineer import FEATURES, LABELS, GROUP_OF
from src.interpret import ea_importance, shap_analysis, compare_countries as CC
from src.models.final import FittedModel
from src.models.spatial_cv import assign_folds
df = pd.read_parquet(DATA_PROC / "dataset.parquet")
train = df[df.split == "train"]
data = {}
for c in ["CN", "IN"]:
    d = train[train.country == c].reset_index(drop=True)
    d[["block", "fold"]] = assign_folds(d, 5, 1.0, seed=0).values
    data[c] = d
    print(c, len(d), "points,", int(d.y.sum()), "presences")
H = {c: R.load_histories(c) for c in data}
final = {c: R.choose_final(H[c]) for c in data}
genomes = {c: R.genome_of(final[c]) for c in data}
pd.DataFrame({c: {"learner": final[c].learner, "n_features": final[c].n_features,
                  "spatial-CV AUC": round(final[c].auc, 3), "TSS": round(final[c].tss, 3),
                  "features": ", ".join(f for f, m in zip(FEATURES, genomes[c].mask) if m)} for c in data})'''),
    md("## Which features does each country's EA keep?"),
    code('''freq = pd.DataFrame({c: ea_importance.top_models_frequency(H[c], FEATURES, 0.01) for c in data})
freq["diff (IN − CN)"] = freq.IN - freq.CN
freq["group"] = freq.index.map(GROUP_OF)
freq.sort_values("diff (IN − CN)")'''),
    code('''order = freq.sort_values("diff (IN − CN)").index
fig, ax = plt.subplots(figsize=(7, 8))
y_ = np.arange(len(order))
ax.barh(y_ + 0.2, freq.loc[order, "CN"], 0.38, color=P.COUNTRY_COLORS["CN"], label="China")
ax.barh(y_ - 0.2, freq.loc[order, "IN"], 0.38, color=P.COUNTRY_COLORS["IN"], label="India")
ax.set_yticks(y_, [LABELS[f] for f in order]); ax.set_xlim(0, 1)
ax.set(xlabel="fraction of near-best models (≤0.01 AUC from best) using the feature",
       title="EA feature selection: China-only vs India-only runs"); ax.legend(loc="lower right")
fig.savefig(FIGURES / "05_ea_frequency_cn_in.png")'''),
    md("## SHAP rankings side by side"),
    code('''shap_rank = {}
fms = {}
for c, d in data.items():
    fms[c] = FittedModel(genomes[c], FEATURES).fit(d, d.y.values)
    sv = shap_analysis.shap_values(fms[c], d, n_explain=400)
    shap_rank[c] = shap_analysis.global_importance(sv)
# group-level share of SHAP importance
grp = pd.DataFrame({c: s.groupby(s.index.map(GROUP_OF)).sum() / s.sum() for c, s in shap_rank.items()})
display(grp.round(3).rename(index=str))
CC.compare_rankings(shap_rank).round(4)'''),
    code('''fig, ax = plt.subplots(figsize=(6, 2.8))
left = np.zeros(2)
for gname, col in P.GROUP_COLORS.items():
    v = grp.reindex([gname]).fillna(0).values[0]
    ax.barh(["China", "India"], v, left=left, color=col, label=gname, height=0.55, edgecolor="white", lw=2)
    for i, (l, w) in enumerate(zip(left, v)):
        if w > 0.06:
            ax.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", color="white" if gname != "soil" else P.INK)
    left += v
ax.set(xlim=(0, 1), title="Share of SHAP importance by variable group"); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
P.no_grid(ax); fig.savefig(FIGURES / "05_shap_groups_cn_in.png")'''),
    md("## Cross-transfer AUC matrix"),
    code('''CT = CC.cross_transfer(genomes, data, FEATURES)
CT.index = [f"trained on {i}" for i in CT.index]; CT.columns = [f"tested on {c}" for c in CT.columns]
CT.to_csv(RESULTS / "cross_transfer.csv"); CT.round(3)'''),
    md("""Diagonal = spatial CV inside the country; off-diagonal = transfer. A large drop from the
diagonal to the off-diagonal means tea in the two countries occupies different conditions
(or that one country's range does not cover the other's)."""),
    md("## Niche overlap in environmental space (Schoener's D)"),
    code('''env_feats = [f for f in FEATURES if f not in ("ph_dev5", "rain_deficit")]
NO = CC.niche_overlap(train, env_feats, "CN", "IN", n_perm=30)
print(f"Schoener's D = {NO['D']:.3f}; niche-equivalency p = {NO['p_equivalency']:.3f} "
      f"(PC1 {NO['explained'][0]:.0%}, PC2 {NO['explained'][1]:.0%} of variance)")
NO["loadings"].assign(absPC1=lambda d: d.PC1.abs()).sort_values("absPC1", ascending=False).head(8).drop(columns="absPC1")'''),
    code('''fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ext = [NO["gx"].min(), NO["gx"].max(), NO["gy"].min(), NO["gy"].max()]
for ax, key, env, c, name in [(axes[0], "z_a", "env_a", "CN", "China"), (axes[1], "z_b", "env_b", "IN", "India")]:
    ax.imshow(NO[key], origin="lower", extent=ext, aspect="auto", cmap="Greys")
    ax.contour(NO["gx"], NO["gy"], NO[env], levels=[0.05], colors=P.INK2, linewidths=1)
    sc = NO["scores_a" if c == "CN" else "scores_b"]
    ax.scatter(sc[:, 0], sc[:, 1], s=3, color=P.COUNTRY_COLORS[c], alpha=0.5)
    ax.set(title=f"{name}: occupancy (grey) and presences", xlabel="PC1", ylabel="PC2"); P.no_grid(ax)
axes[2].hist(NO["null"], bins=20, color=P.INK2, alpha=0.6)
axes[2].axvline(NO["D"], color=P.SERIES[7], lw=2)
axes[2].set(title=f"Equivalency test: observed D = {NO['D']:.2f}", xlabel="D under shuffled country labels")
fig.tight_layout(); fig.savefig(FIGURES / "05_niche_overlap.png")'''),
    md("## Hypothesis check: climate at presences"),
    code('''vars_ = ["bio1", "bio6", "bio4", "bio12", "bio15", "bio17", "elev", "soil_ph", "soil_soc", "frost_months"]
pres = train[(train.y == 1) & train.country.isin(["CN", "IN"])]
tab = pres.groupby("country")[vars_].median().T
tab.index = [LABELS[v] for v in vars_]
from scipy.stats import mannwhitneyu
tab["Mann-Whitney p"] = [mannwhitneyu(pres.loc[pres.country == "CN", v], pres.loc[pres.country == "IN", v]).pvalue for v in vars_]
tab.round(3)'''),
]

# --------------------------------------------------------------------------- 06
NOTEBOOKS["06_maps.ipynb"] = [
    md("""# 06 · Suitability, variety and MESS maps for undeveloped regions
**Plan §7.** The chosen species model is projected onto the 5′ raster stack of each candidate
region and thresholded at max-TSS. The variety model gives P(*assamica*) where tea is suitable.
MESS flags cells outside the training conditions, and local SHAP values name the limiting
factor in suitable and near-suitable cells. East Africa (held out from all training) is mapped
first as a sanity check against its real tea estates."""),
    code(SETUP),
    code('''from src.ea import results as R
from src.features.engineer import FEATURES, LABELS
from src.mapping.project import project_region, region_summary
from src.mapping.variety_map import variety_dataset, draw_borders, variety_raster, variety_cmap, VARIETY_COLORS
from src.models.final import FittedModel, load_genome
df = pd.read_parquet(DATA_PROC / "dataset.parquet")
train = df[df.split == "train"].reset_index(drop=True)
species = FittedModel(load_genome(RESULTS / "final_genome.json"), FEATURES).fit(train, train.y.values, folds=train.fold.values)
vd = variety_dataset(df)
hv = R.load_histories("variety")
vrow = R.choose_final(hv, tol=0.01)
variety = FittedModel(R.genome_of(vrow), FEATURES).fit(vd, vd.y.values)
print("species:", species.describe())
print(f"variety model: {vrow.learner}, {vrow.n_features} features, spatial-CV AUC {vrow.auc:.3f} "
      f"on {len(vd)} labelled presences ({int(vd.y.sum())} assamica)")
print("variety features:", variety.features)'''),
    md("## East Africa hold-out: predicted suitability vs real records"),
    code('''ea = project_region(EAST_AFRICA_BBOX, species, variety, train, limiting=False)
hold = df[(df.split == "holdout") & (df.y == 1)]
b = EAST_AFRICA_BBOX
fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
im = axes[0].imshow(ea["suitability"], extent=[b[0], b[2], b[1], b[3]], cmap=P.SUIT_CMAP, vmin=0, vmax=1)
draw_borders(axes[0], b); axes[0].scatter(hold.lon, hold.lat, s=14, marker="^", color=P.SERIES[1], edgecolor="white", lw=0.5, label="GBIF tea records (never seen in training)")
axes[0].legend(loc="lower left"); plt.colorbar(im, ax=axes[0], shrink=0.7, label="suitability")
axes[0].set_title("East Africa (hold-out): suitability"); P.no_grid(axes[0])
im2 = axes[1].imshow(np.clip(ea["mess"], -50, 50), extent=[b[0], b[2], b[1], b[3]], cmap=P.DIV_CMAP + "", vmin=-50, vmax=50)
draw_borders(axes[1], b); plt.colorbar(im2, ax=axes[1], shrink=0.7, label="MESS (< 0 = extrapolation)")
axes[1].set_title("MESS: similarity to training conditions"); P.no_grid(axes[1])
fig.tight_layout(); fig.savefig(FIGURES / "06_east_africa.png")
c = ea["cells"]; from src.data import grid
r, cc = grid.rowcol(hold.lon, hold.lat)
print(f"threshold (max-TSS) = {species.threshold:.3f}; {100*c.suitable.mean():.1f}% of East African cells predicted suitable")'''),
    md("## Candidate regions"),
    code('''res, rows = {}, []
for name, bbox in CANDIDATE_REGIONS.items():
    res[name] = project_region(bbox, species, variety, train, limiting=True, max_limiting_cells=300)
    rows.append(region_summary(name, res[name]))
summ = pd.DataFrame(rows).set_index("region").sort_values("suitable_and_reliable", ascending=False)
summ.to_csv(RESULTS / "candidate_regions.csv"); summ'''),
    code('''def region_panel(name, out=None):
    r, b = res[name], CANDIDATE_REGIONS[name]
    ext = [b[0], b[2], b[1], b[3]]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    im = axes[0].imshow(r["suitability"], extent=ext, cmap=P.SUIT_CMAP, vmin=0, vmax=1)
    axes[0].contour(r["suitability"], levels=[species.threshold], extent=ext, origin="upper", colors=P.INK, linewidths=0.8)
    plt.colorbar(im, ax=axes[0], shrink=0.75); axes[0].set_title("Suitability (line = max-TSS threshold)")
    axes[1].imshow(variety_raster(r), extent=ext, cmap=variety_cmap(), vmin=-0.5, vmax=3.5, interpolation="nearest")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=c, label=k) for k, c in VARIETY_COLORS.items()], loc="lower left", fontsize=7)
    axes[1].set_title("Recommended variety")
    im3 = axes[2].imshow(np.clip(r["mess"], -50, 50), extent=ext, cmap=P.DIV_CMAP, vmin=-50, vmax=50)
    plt.colorbar(im3, ax=axes[2], shrink=0.75); axes[2].set_title("MESS (< 0 = extrapolation)")
    cells = r["cells"].dropna(subset=["limiting"]) if "limiting" in r["cells"] else r["cells"].iloc[:0]
    if len(cells):
        top = cells.limiting.value_counts().index[:5]
        for i, f in enumerate(top):
            s = cells[cells.limiting == f]
            axes[3].scatter(s.lon, s.lat, s=7, color=P.SERIES[i], label=LABELS[f], marker="s")
        axes[3].legend(loc="lower left", fontsize=7, markerscale=1.5)
    axes[3].set_title("Limiting factor (most negative local SHAP)")
    for ax in axes:
        draw_borders(ax, b); P.no_grid(ax)
    fig.suptitle(name, fontweight="bold"); fig.tight_layout()
    if out: fig.savefig(out)
    return fig

for name in summ.index:
    region_panel(name, FIGURES / f"06_region_{name.split(' ')[0].lower()}.png"); plt.show()'''),
    md("## Regional ranking"),
    code('''fig, ax = plt.subplots(figsize=(8, 4.5))
s = summ.sort_values("suitable_and_reliable")
ax.barh(s.index, s.suitable_and_reliable * 85, color=P.SERIES[5], height=0.6, label="suitable, within training conditions")
ax.barh(s.index, (s.suitable_cells - s.suitable_and_reliable) * 85, left=s.suitable_and_reliable * 85,
        color=P.SERIES[5], alpha=0.35, height=0.6, label="suitable, but extrapolated (MESS < 0)")
ax.set(xlabel="approx. suitable area (km², 5′ cells ≈ 85 km²)", title="Tea-suitable area by candidate region")
ax.legend(loc="lower right"); fig.savefig(FIGURES / "06_region_ranking.png")'''),
    md("""**Caveats.** 5′ climate and 5 km soil grids are regional screening tools, not site
recommendations. Cultivated tea reflects human choices as well as environment. Variety
recommendations rest on proxy labels. Cells with MESS < 0 are extrapolations and should be
treated with caution."""),
]


def main():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (tea-ea .venv)", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        with open(NB_DIR / name, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print("wrote", name)


if __name__ == "__main__":
    main()
