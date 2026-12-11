import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.ea import baselines, nsga2
from src.ea.fitness import Evaluator, max_tss
from src.ea.genome import Genome, random_genome, repair
from src.ea.operators import crossover, mutate, polynomial_mutation, sbx
from src.mapping.mess import mess
from src.models import registry
from src.models.spatial_cv import assign_folds


def test_non_dominated_sort_and_crowding():
    F = np.array([[1, 5], [2, 3], [3, 1], [2, 4], [4, 4]], float)
    fronts = nsga2.fast_non_dominated_sort(F)
    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3}
    assert set(fronts[2]) == {4}
    d = nsga2.crowding_distance(F[fronts[0]])
    assert np.isinf(d[0]) and np.isinf(d[2]) and np.isfinite(d[1])


def test_operators_respect_bounds_and_repair():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = random_genome(rng, 10), random_genome(rng, 10)
        c1, c2 = crossover(a, b, rng)
        for c in (mutate(c1, rng, p_learner=0.5), mutate(c2, rng)):
            assert c.mask.sum() >= 2
            assert np.all((c.hp >= 0) & (c.hp <= 1))
            assert 0 <= c.learner < len(registry.LEARNERS)
    x, y = sbx(np.array([0.1, 0.9]), np.array([0.8, 0.2]), rng, p_gene=1.0)
    assert np.all((x >= 0) & (x <= 1)) and np.all((y >= 0) & (y <= 1))
    assert np.all((polynomial_mutation(np.array([0.0, 1.0]), rng, p_gene=1) >= 0))
    g = repair(Genome(0, np.zeros(4), np.zeros(5, bool)), rng)
    assert g.mask.sum() == 2


def test_crossover_different_learners_keeps_blocks():
    rng = np.random.default_rng(1)
    a = Genome(0, np.full(4, 0.1), np.ones(6, bool))
    b = Genome(1, np.full(4, 0.9), np.zeros(6, bool))
    c1, c2 = crossover(a, b, rng)
    for c in (c1, c2):
        assert (c.learner == 0 and np.allclose(c.hp, 0.1)) or (c.learner == 1 and np.allclose(c.hp, 0.9))


def test_decode_all_learners():
    for i in range(len(registry.LEARNERS)):
        for g in (np.zeros(4), np.ones(4), np.full(4, 0.5)):
            registry.build(i, g)
            registry.decode(i, g)


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n) > 0.5).astype(int)
    df = pd.DataFrame({"lon": rng.uniform(0, 10, n), "lat": rng.uniform(0, 10, n), "y": y})
    folds = assign_folds(df, 3, 2.0, seed=0).fold.values
    return X, y, folds


def test_evaluator_cache_budget_and_nsga2():
    X, y, folds = _toy()
    names = [f"x{i}" for i in range(5)]
    ev = Evaluator(X, y, folds, names, n_jobs=1)
    g = Genome(0, np.full(4, 0.5), np.array([1, 1, 0, 0, 0], bool))
    r1 = ev.evaluate(g)
    r2 = ev.evaluate(g.copy())
    assert ev.n_evals == 1 and r1 is r2 and r1["auc"] > 0.8
    pop, log = nsga2.run(ev, ("auc", "n_features"), pop_size=6, generations=2, budget=12,
                         seed=0, verbose=False)
    assert ev.n_evals <= 12
    front = nsga2.pareto_front(pop)
    assert len(front) >= 1
    assert baselines.hypervolume_2d(ev.history, 5) > 0


def test_tss_and_mess():
    y = np.array([0, 0, 1, 1])
    tss, thr = max_tss(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert tss == 1.0
    ref = pd.DataFrame({"a": np.arange(10.0)})
    val, _ = mess(ref, pd.DataFrame({"a": [5.0, 20.0]}), ["a"])
    assert val[0] > 0 and val[1] < 0
