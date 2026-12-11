"""Fitness evaluation on spatial-CV folds, with caching and parallel evaluation (Plan §5.2).

"Fitness" = how good a genome is. To score a genome we build its model, run
spatial cross-validation, and record:
- AUC: area under the ROC curve. 0.5 = random guessing, 1.0 = perfect ranking.
  It answers "if I pick one tea record and one background point at random, how
  often does the model give the tea record the higher score?"
  Video: StatQuest, "ROC and AUC, Clearly Explained" https://www.youtube.com/watch?v=4jRBRDbJemM
- TSS: true skill statistic (below).
- AUC on China rows and India rows separately (for the China-vs-India questions).

Packages: scikit-learn metrics; joblib to fit several models at once on all CPU cores.
"""
from __future__ import annotations

import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve

from src.ea.genome import Genome
from src.models import registry
from src.models.spatial_cv import iter_folds


def max_tss(y, s):
    """True skill statistic (sensitivity + specificity - 1) at its best threshold.

    To draw a yes/no map we need a cut-off: score >= threshold means "suitable".
    TSS = (share of tea records called suitable) + (share of background called
    unsuitable) - 1. We try every threshold on the ROC curve and keep the best
    one (Allouche et al. 2006, https://doi.org/10.1111/j.1365-2664.2006.01214.x).
    Returns (best TSS, threshold that gives it).
    """
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr  # = sensitivity + specificity - 1
    i = int(np.argmax(j))
    return float(j[i]), float(thr[i])


def safe_auc(y, s):
    """AUC, or NaN if the rows contain only one class (AUC needs both)."""
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def cv_predict(learner, hp, X, y, folds, seed=0):
    """Out-of-fold scores and per-fold AUCs.

    For each fold: train on the other folds, score this fold. Afterwards every
    row has exactly one score, from a model that never saw it ("out-of-fold").
    """
    oof = np.full(len(y), np.nan)
    aucs = []
    for _, tr, te in iter_folds(folds):
        m = registry.build(learner, hp, seed=seed)
        registry.fit(m, X[tr], y[tr], learner, seed=seed)
        oof[te] = registry.score(m, X[te])
        aucs.append(safe_auc(y[te], oof[te]))
    return oof, aucs


def _evaluate(learner, hp, mask, X, y, folds, groups, group_names, seed):
    """Score one genome. Kept as a plain function (not a method) so joblib can run it in parallel."""
    t0 = time.perf_counter()
    try:
        oof, aucs = cv_predict(learner, hp, X[:, mask], y, folds, seed)  # X[:, mask] = selected features only
        ok = ~np.isnan(oof)
        tss, _ = max_tss(y[ok], oof[ok])
        # auc = mean of the 5 fold AUCs (our main objective); auc_sd = how much it varies by fold
        res = {"auc": float(np.nanmean(aucs)), "auc_sd": float(np.nanstd(aucs)),
               "auc_pooled": safe_auc(y[ok], oof[ok]), "tss": tss}
        for gname in group_names:  # e.g. AUC on China rows only, India rows only
            sel = ok & (groups == gname)
            res[f"auc_{gname}"] = safe_auc(y[sel], oof[sel]) if sel.sum() > 10 else np.nan
    except Exception as e:  # a bad hyperparameter combo should not crash the run
        res = {"auc": 0.5, "auc_sd": np.nan, "auc_pooled": 0.5, "tss": 0.0, "error": repr(e)}
        for gname in group_names:
            res[f"auc_{gname}"] = 0.5
    res["seconds"] = time.perf_counter() - t0
    return res


class Evaluator:
    """Caches fitness by genome key and records every *unique* evaluation in order, so all
    search methods can be compared on the same evaluation budget.

    Fairness matters here: to say "NSGA-II beats random search", both must get the
    same number of model fits. `history` lists every new fit in order, and
    `budget` stops a method once it has used its share. Repeats come from the cache for free.
    """

    def __init__(self, X, y, folds, feature_names, groups=None, group_names=("CN", "IN"),
                 n_jobs: int = -1, seed: int = 0):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, int)
        self.folds = np.asarray(folds, int)
        self.feature_names = list(feature_names)
        self.groups = np.asarray(groups) if groups is not None else np.array([""] * len(y))
        self.group_names = [g for g in group_names if (self.groups == g).any()]
        self.n_jobs = n_jobs  # -1 = use every CPU core
        self.seed = seed
        self.cache: dict[str, dict] = {}   # genome key -> fitness
        self.history: list[dict] = []      # every unique evaluation, in order

    @property
    def n_evals(self) -> int:
        """Number of unique models fitted so far (this is what the budget counts)."""
        return len(self.history)

    def evaluate_many(self, genomes: list[Genome], budget: int | None = None) -> list[dict]:
        """Score a list of genomes, fitting only the ones not seen before (in parallel).

        If the budget runs out, the leftover genomes get fitness None and the caller drops them.
        """
        # 1) work out which genomes are genuinely new
        todo = {}
        for g in genomes:
            k = g.key()
            if k not in self.cache and k not in todo:
                if budget is not None and self.n_evals + len(todo) >= budget:
                    continue
                todo[k] = g
        # 2) fit the new ones in parallel; "loky" runs each in its own process
        if todo:
            items = list(todo.items())
            res = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(_evaluate)(g.learner, g.hp, g.mask, self.X, self.y, self.folds,
                                   self.groups, self.group_names, self.seed) for _, g in items)
            # 3) record results in the cache and the history
            for (k, g), r in zip(items, res):
                r = {**r, "n_features": g.n_features, "learner": registry.LEARNERS[g.learner],
                     "key": k, "genome": g.to_dict(), "eval": self.n_evals + 1}
                if self.group_names:
                    # auc_gap = |AUC China - AUC India|: an optional third objective
                    vals = [r[f"auc_{n}"] for n in self.group_names]
                    r["auc_gap"] = float(abs(vals[0] - vals[-1])) if len(vals) > 1 else 0.0
                self.cache[k] = r
                self.history.append(r)
        # 4) attach a fitness to every genome we were given (cached or new)
        out = []
        for g in genomes:
            g.fitness = self.cache.get(g.key())
            out.append(g.fitness)
        return out

    def evaluate(self, g: Genome) -> dict:
        return self.evaluate_many([g])[0]
