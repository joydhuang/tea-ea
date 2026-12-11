"""Baselines with the same evaluation budget as the EA (Plan §5.4), plus metrics for
comparing search methods: convergence curves, hypervolume and Wilcoxon tests.

A new method only means something next to simpler alternatives. Every baseline
below searches the same space and gets the same number of model fits (budget)
as NSGA-II:
- default RF:     no search at all, just scikit-learn's default random forest
- random search:  random genomes
- grid search:    a coarse grid of settings (all features)
- Optuna TPE:     Bayesian optimisation, a smarter guesser
                  (Optuna tutorial: https://optuna.readthedocs.io/en/stable/tutorial/)
- GA:             our EA with ONE objective (AUC only), run by nsga2.run(objectives=("auc",))
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.ea.fitness import Evaluator
from src.ea.genome import Genome, random_genome
from src.models.registry import LEARNERS, N_HP


def default_rf(evaluator: Evaluator) -> dict:
    """scikit-learn's default Random Forest on all features (n_estimators=100, max_depth=None,
    min_samples_leaf=1, max_features='sqrt').

    The genes below are registry.decode run backwards, so they decode to those defaults.
    """
    n = len(evaluator.feature_names)
    hp = np.array([(100 - 50) / 350, 1.0, 0.0, (np.sqrt(n) / n - 0.1) / 0.9])
    g = Genome(LEARNERS.index("random_forest"), hp, np.ones(n, bool))
    return evaluator.evaluate(g)


def random_search(evaluator: Evaluator, budget: int, seed: int = 0, batch: int = 32):
    """Evaluate random genomes in batches of 32 until the budget is used.

    `tries` stops the loop if random genomes keep repeating cached ones (unlikely).
    """
    rng = np.random.default_rng(seed)
    n = len(evaluator.feature_names)
    tries = 0
    while evaluator.n_evals < budget and tries < budget * 5:
        evaluator.evaluate_many([random_genome(rng, n) for _ in range(batch)], budget)
        tries += batch


def grid_search(evaluator: Evaluator, budget: int, seed: int = 0, levels=(0.1, 0.5, 0.9)):
    """Coarse grid over every learner's hyperparameters using all features (a grid cannot
    search 2^n feature subsets).  Learners are interleaved round-robin; the grid is
    truncated at the budget, and its order within a learner is shuffled by seed.

    2^33 is about 8.6 billion feature subsets, which is why grid search keeps all features.
    """
    rng = np.random.default_rng(seed)
    n = len(evaluator.feature_names)
    n_hp_used = {"logreg_l1": 1, "random_forest": 4, "lightgbm": 4, "svm_rbf": 2, "mlp": 4,
                 "maxent_glm": 2}  # how many of the 4 genes each learner actually reads
    per_learner = []
    for li, name in enumerate(LEARNERS):
        k = n_hp_used[name]
        pts = list(itertools.product(levels, repeat=k))  # every combination of low/mid/high
        rng.shuffle(pts)
        per_learner.append([Genome(li, np.array(list(p) + [0.5] * (N_HP - k)), np.ones(n, bool))
                            for p in pts])
    # Round-robin: learner 0's 1st point, learner 1's 1st point, ..., then everyone's 2nd point, ...
    # so a small budget still tries every learner.
    order = [g for tup in itertools.zip_longest(*per_learner) for g in tup if g is not None]
    for i in range(0, len(order), 32):
        if evaluator.n_evals >= budget:
            break
        evaluator.evaluate_many(order[i:i + 32], budget)


def optuna_tpe(evaluator: Evaluator, budget: int, seed: int = 0, batch: int = 8):
    """Bayesian optimisation (TPE) over the same genome space, maximizing spatial-CV AUC.

    TPE (Tree-structured Parzen Estimator) builds a probability model of "where
    good settings are" from past trials and proposes new ones from it. We use
    Optuna's ask/tell interface so we can send trials through our own Evaluator
    (same cache, same budget).
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n = len(evaluator.feature_names)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))

    def ask():
        # Optuna proposes one value per gene; together they form a genome
        t = study.ask()
        learner = t.suggest_categorical("learner", list(range(len(LEARNERS))))
        hp = np.array([t.suggest_float(f"hp{i}", 0, 1) for i in range(N_HP)])
        mask = np.array([t.suggest_int(f"f_{f}", 0, 1) for f in evaluator.feature_names], bool)
        if mask.sum() < 2:
            mask[np.random.default_rng(t.number).choice(n, 2, replace=False)] = True
        return t, Genome(learner, hp, mask)

    stall = 0
    while evaluator.n_evals < budget and stall < 50:
        before = evaluator.n_evals
        trials = [ask() for _ in range(batch)]   # small batches keep TPE informed but parallel
        res = evaluator.evaluate_many([g for _, g in trials], budget)
        for (t, _), r in zip(trials, res):  # tell Optuna how each proposal scored
            study.tell(t, r["auc"] if r is not None else None,
                       state=None if r is not None else optuna.trial.TrialState.FAIL)
        stall = stall + 1 if evaluator.n_evals == before else 0  # give up if nothing new for 50 rounds
    return study


# ------------------------------------------------------------------ comparison metrics
def convergence(history: list[dict]) -> pd.DataFrame:
    """Best AUC found so far after each evaluation (the "convergence curve" in notebook 03)."""
    h = pd.DataFrame(history)[["eval", "auc", "n_features"]].sort_values("eval")
    h["best_auc"] = h["auc"].cummax()  # running maximum
    return h


def nondominated(points: np.ndarray) -> np.ndarray:
    """Mask of non-dominated rows (all objectives minimized)."""
    keep = np.ones(len(points), bool)
    for i, p in enumerate(points):
        if keep[i]:
            dom = np.all(points <= p, axis=1) & np.any(points < p, axis=1)  # anyone better than p?
            if dom.any():
                keep[i] = False
    return keep


def hypervolume_2d(history: list[dict], n_total: int, ref=(0.5, 1.0)) -> float:
    """Hypervolume of the (1-AUC, n_features/n_total) front of everything a method evaluated.
    Reference point: AUC 0.5 (random) and all features.  Larger is better.

    Hypervolume = the area "dominated" by a method's Pareto front, measured up to a
    reference point. One number that rewards being accurate AND simple AND covering
    the whole trade-off. We add up rectangles from left to right along the front.
    """
    P = np.array([[1 - h["auc"], h["n_features"] / n_total] for h in history])
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] <= ref[1])]  # ignore models worse than the reference
    if len(P) == 0:
        return 0.0
    P = P[nondominated(P)]
    P = P[np.argsort(P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in P:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)  # width x height of the next rectangle
            prev_y = y
    return float(hv)


def wilcoxon_table(df: pd.DataFrame, metric: str, ours: str = "NSGA-II") -> pd.DataFrame:
    """Paired (by seed) one-sided Wilcoxon signed-rank tests: ours > other.

    Each seed gives one result per method, so results are *paired*. The Wilcoxon
    signed-rank test is the non-parametric version of a paired t-test (no
    normality assumption). With only 2 seeds the smallest possible p-value is
    0.25, so you need 5+ seeds before p < 0.05 is even possible.
    """
    from scipy.stats import wilcoxon
    piv = df.pivot(index="seed", columns="method", values=metric)
    rows = []
    for m in piv.columns:
        if m == ours:
            continue
        a, b = piv[ours], piv[m]
        diff = (a - b).dropna()
        try:
            p = wilcoxon(diff, alternative="greater").pvalue if (diff != 0).any() else 1.0
        except ValueError:
            p = np.nan
        rows.append({"vs": m, "metric": metric, "mean_diff": diff.mean(), "wins": int((diff > 0).sum()),
                     "n": len(diff), "p_value": p})
    return pd.DataFrame(rows)
