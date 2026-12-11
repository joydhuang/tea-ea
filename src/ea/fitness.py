"""Fitness evaluation on spatial-CV folds, with caching and parallel evaluation (Plan §5.2)."""
from __future__ import annotations

import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve

from src.ea.genome import Genome
from src.models import registry
from src.models.spatial_cv import iter_folds


def max_tss(y, s):
    """True skill statistic (sensitivity + specificity - 1) at its best threshold."""
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(j[i]), float(thr[i])


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def cv_predict(learner, hp, X, y, folds, seed=0):
    """Out-of-fold scores and per-fold AUCs."""
    oof = np.full(len(y), np.nan)
    aucs = []
    for _, tr, te in iter_folds(folds):
        m = registry.build(learner, hp, seed=seed)
        registry.fit(m, X[tr], y[tr], learner, seed=seed)
        oof[te] = registry.score(m, X[te])
        aucs.append(safe_auc(y[te], oof[te]))
    return oof, aucs


def _evaluate(learner, hp, mask, X, y, folds, groups, group_names, seed):
    t0 = time.perf_counter()
    try:
        oof, aucs = cv_predict(learner, hp, X[:, mask], y, folds, seed)
        ok = ~np.isnan(oof)
        tss, _ = max_tss(y[ok], oof[ok])
        res = {"auc": float(np.nanmean(aucs)), "auc_sd": float(np.nanstd(aucs)),
               "auc_pooled": safe_auc(y[ok], oof[ok]), "tss": tss}
        for gname in group_names:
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
    search methods can be compared on the same evaluation budget."""

    def __init__(self, X, y, folds, feature_names, groups=None, group_names=("CN", "IN"),
                 n_jobs: int = -1, seed: int = 0):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, int)
        self.folds = np.asarray(folds, int)
        self.feature_names = list(feature_names)
        self.groups = np.asarray(groups) if groups is not None else np.array([""] * len(y))
        self.group_names = [g for g in group_names if (self.groups == g).any()]
        self.n_jobs = n_jobs
        self.seed = seed
        self.cache: dict[str, dict] = {}
        self.history: list[dict] = []

    @property
    def n_evals(self) -> int:
        return len(self.history)

    def evaluate_many(self, genomes: list[Genome], budget: int | None = None) -> list[dict]:
        todo = {}
        for g in genomes:
            k = g.key()
            if k not in self.cache and k not in todo:
                if budget is not None and self.n_evals + len(todo) >= budget:
                    continue
                todo[k] = g
        if todo:
            items = list(todo.items())
            res = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(_evaluate)(g.learner, g.hp, g.mask, self.X, self.y, self.folds,
                                   self.groups, self.group_names, self.seed) for _, g in items)
            for (k, g), r in zip(items, res):
                r = {**r, "n_features": g.n_features, "learner": registry.LEARNERS[g.learner],
                     "key": k, "genome": g.to_dict(), "eval": self.n_evals + 1}
                if self.group_names:
                    vals = [r[f"auc_{n}"] for n in self.group_names]
                    r["auc_gap"] = float(abs(vals[0] - vals[-1])) if len(vals) > 1 else 0.0
                self.cache[k] = r
                self.history.append(r)
        out = []
        for g in genomes:
            g.fitness = self.cache.get(g.key())
            out.append(g.fitness)
        return out

    def evaluate(self, g: Genome) -> dict:
        return self.evaluate_many([g])[0]
