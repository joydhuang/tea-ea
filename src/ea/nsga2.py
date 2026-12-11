"""NSGA-II (Deb et al. 2002) over mixed genomes, plus a single-objective GA mode (Plan §5)."""
from __future__ import annotations

import numpy as np

from src.ea.fitness import Evaluator
from src.ea.genome import Genome, random_genome
from src.ea.operators import crossover, mutate

# objective name -> function(fitness dict) returning a value to MINIMIZE
OBJECTIVES = {
    "auc": lambda f: -f["auc"],
    "n_features": lambda f: f["n_features"],
    "auc_gap": lambda f: f.get("auc_gap", 0.0),
}


def objective_matrix(pop, objectives):
    return np.array([[OBJECTIVES[o](g.fitness) for o in objectives] for g in pop], float)


def fast_non_dominated_sort(F: np.ndarray) -> list[np.ndarray]:
    n = len(F)
    dominates = [[] for _ in range(n)]
    dom_count = np.zeros(n, int)
    for i in range(n):
        le = np.all(F[i] <= F, axis=1)
        lt = np.any(F[i] < F, axis=1)
        dominated_by_i = np.where(le & lt)[0]
        dominates[i] = dominated_by_i
        ge = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        dom_count[i] = ge.sum()
    fronts = []
    current = np.where(dom_count == 0)[0]
    while len(current):
        fronts.append(current)
        nxt = []
        for i in current:
            for j in dominates[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        current = np.array(sorted(set(nxt)), int)
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        rng = F[order[-1], k] - F[order[0], k]
        d[order[0]] = d[order[-1]] = np.inf
        if rng == 0:
            continue
        d[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / rng
    return d


def rank_and_crowding(F):
    rank = np.zeros(len(F), int)
    crowd = np.zeros(len(F))
    for r, front in enumerate(fast_non_dominated_sort(F)):
        rank[front] = r
        crowd[front] = crowding_distance(F[front])
    return rank, crowd


def survival(pop, objectives, n):
    seen, uniq = set(), []
    for g in pop:  # drop duplicate models so the population keeps its diversity
        k = g.key()
        if k not in seen:
            seen.add(k)
            uniq.append(g)
    pop = uniq
    F = objective_matrix(pop, objectives)
    rank, crowd = rank_and_crowding(F)
    order = np.lexsort((-crowd, rank))
    return [pop[i] for i in order[:n]]


def crowded_tournament(pop, rank, crowd, rng):
    i, j = rng.choice(len(pop), 2, replace=False)
    if rank[i] != rank[j]:
        return pop[i] if rank[i] < rank[j] else pop[j]
    if crowd[i] != crowd[j]:
        return pop[i] if crowd[i] > crowd[j] else pop[j]
    return pop[i] if rng.random() < 0.5 else pop[j]


def run(evaluator: Evaluator, objectives=("auc", "n_features"), pop_size: int = 40,
        generations: int = 30, budget: int | None = None, p_crossover: float = 0.9,
        p_learner: float = 0.05, seed: int = 0, init=None, verbose: bool = True, callback=None):
    """Run NSGA-II (or a single-objective GA when objectives=('auc',)).

    budget caps the number of *unique* model evaluations so that the comparison with the
    baselines is fair.  Returns (final population, per-generation log)."""
    rng = np.random.default_rng(seed)
    n_feat = len(evaluator.feature_names)
    pop = list(init) if init else []
    while len(pop) < pop_size:
        pop.append(random_genome(rng, n_feat))
    evaluator.evaluate_many(pop, budget)
    pop = [g for g in pop if g.fitness is not None]
    log = []
    for gen in range(generations + 1):
        F = objective_matrix(pop, objectives)
        rank, crowd = rank_and_crowding(F)
        front0 = [pop[i] for i in np.where(rank == 0)[0]]
        best = max(pop, key=lambda g: g.fitness["auc"])
        log.append({"gen": gen, "n_evals": evaluator.n_evals, "best_auc": best.fitness["auc"],
                    "mean_auc": float(np.mean([g.fitness["auc"] for g in pop])),
                    "mean_n_features": float(np.mean([g.n_features for g in pop])),
                    "front_size": len(front0)})
        if verbose:
            print(f"gen {gen:3d} evals {evaluator.n_evals:5d} best AUC {best.fitness['auc']:.4f} "
                  f"({best.fitness['learner']}, {best.n_features} feats) front {len(front0)}")
        if callback:
            callback(gen, pop)
        if gen == generations or (budget is not None and evaluator.n_evals >= budget):
            break
        children = []
        while len(children) < pop_size:
            a = crowded_tournament(pop, rank, crowd, rng)
            b = crowded_tournament(pop, rank, crowd, rng)
            if rng.random() < p_crossover:
                c1, c2 = crossover(a, b, rng)
            else:
                c1, c2 = a.copy(), b.copy()
            children += [mutate(c1, rng, p_learner), mutate(c2, rng, p_learner)]
        evaluator.evaluate_many(children, budget)
        children = [c for c in children if c.fitness is not None]
        pop = survival(pop + children, objectives, pop_size)
    return pop, log


def pareto_front(pop, objectives=("auc", "n_features")):
    F = objective_matrix(pop, objectives)
    front = fast_non_dominated_sort(F)[0]
    uniq, seen = [], set()
    for i in sorted(front, key=lambda i: tuple(F[i])):
        k = tuple(np.round(F[i], 6))
        if k not in seen:
            seen.add(k)
            uniq.append(pop[i])
    return uniq
