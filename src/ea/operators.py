"""Variation operators (Plan §5.3).

Operators make new genomes from old ones:
- crossover mixes two parents (like children inheriting from two parents);
- mutation makes small random changes (so the search can reach new ideas).

Each part of the genome gets an operator that suits its type:
    feature mask (bits)     uniform crossover + bit-flip mutation
    hyperparameters (reals) SBX crossover + polynomial mutation
    learner (category)      inherited whole, or occasionally switched at random

SBX and polynomial mutation are the standard real-number operators in NSGA-II.
Readable explanation: Deb, "Multi-Objective Optimization Using Evolutionary
Algorithms" (2001), ch. 4; or the pymoo docs:
https://pymoo.org/operators/crossover.html
"""
from __future__ import annotations

import numpy as np

from src.ea.genome import Genome, repair
from src.models.registry import LEARNERS, N_HP


def sbx(a: np.ndarray, b: np.ndarray, rng, eta: float = 15.0, p_gene: float = 0.5):
    """Simulated binary crossover on [0,1]-bounded reals (Deb & Agrawal 1995).

    For each gene, the two children land on either side of the parents' midpoint,
    usually close to the parents. `eta` controls how close: larger eta = children
    look more like their parents. The formula below is the "bounded" version,
    which never produces values outside [0, 1].
    """
    c1, c2 = a.copy(), b.copy()
    for i in range(len(a)):
        # Each gene crosses over with probability p_gene; identical genes have nothing to mix
        if rng.random() > p_gene or abs(a[i] - b[i]) < 1e-12:
            continue
        x1, x2 = min(a[i], b[i]), max(a[i], b[i])
        u = rng.random()
        # beta/alpha shrink the spread when a parent is near the 0 or 1 boundary
        beta = 1.0 + 2.0 * min(x1, 1 - x2) / (x2 - x1)
        alpha = 2.0 - beta ** -(eta + 1)
        bq = (u * alpha) ** (1 / (eta + 1)) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / (eta + 1))
        y1 = 0.5 * ((x1 + x2) - bq * (x2 - x1))
        y2 = 0.5 * ((x1 + x2) + bq * (x2 - x1))
        y1, y2 = np.clip([y1, y2], 0, 1)
        if rng.random() < 0.5:  # randomly decide which child gets which value
            y1, y2 = y2, y1
        c1[i], c2[i] = y1, y2
    return c1, c2


def polynomial_mutation(x: np.ndarray, rng, eta: float = 20.0, p_gene: float | None = None):
    """Nudge each real gene with probability p_gene (default 1/len(x), i.e. ~one gene).

    Small nudges are much more likely than big jumps; eta controls this (larger = smaller nudges).
    """
    p_gene = 1.0 / len(x) if p_gene is None else p_gene
    y = x.copy()
    for i in range(len(x)):
        if rng.random() >= p_gene:
            continue
        u = rng.random()
        d1, d2 = y[i], 1 - y[i]  # distance to the lower and upper bounds
        if u < 0.5:   # move down
            dq = (2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)) ** (1 / (eta + 1)) - 1
        else:         # move up
            dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)) ** (1 / (eta + 1))
        y[i] = np.clip(y[i] + dq, 0, 1)
    return y


def crossover(p1: Genome, p2: Genome, rng) -> tuple[Genome, Genome]:
    """Uniform crossover on the mask; SBX on hyperparameters when the learners match,
    otherwise each child inherits one parent's learner *and* its hyperparameter block.

    Why not mix hyperparameters across learners? Gene 0 means "number of trees"
    for a random forest but "learning rate" for LightGBM, so averaging them would
    be meaningless.
    """
    # Uniform crossover: for each feature, flip a coin to decide which parent's bit each child gets
    swap = rng.random(len(p1.mask)) < 0.5
    m1 = np.where(swap, p2.mask, p1.mask)
    m2 = np.where(swap, p1.mask, p2.mask)
    if p1.learner == p2.learner:
        h1, h2 = sbx(p1.hp, p2.hp, rng)
        l1 = l2 = p1.learner
    else:
        first, second = (p1, p2) if rng.random() < 0.5 else (p2, p1)
        l1, h1 = first.learner, first.hp.copy()
        l2, h2 = second.learner, second.hp.copy()
    return Genome(l1, h1, m1), Genome(l2, h2, m2)


def mutate(g: Genome, rng, p_learner: float = 0.05, p_bit: float | None = None) -> Genome:
    """Return a mutated copy of g.

    - each feature bit flips with probability p_bit (default 1/33, about one flip);
    - with probability p_learner (5%) switch to a different learner with fresh random
      settings; otherwise nudge the current settings.
    """
    g = g.copy()
    n = len(g.mask)
    p_bit = 1.0 / n if p_bit is None else p_bit
    flip = rng.random(n) < p_bit
    g.mask = np.where(flip, ~g.mask, g.mask)  # ~ flips True <-> False
    if rng.random() < p_learner:
        choices = [i for i in range(len(LEARNERS)) if i != g.learner]
        g.learner = int(rng.choice(choices))
        g.hp = rng.random(N_HP)          # learner switch re-samples hyperparameters
    else:
        g.hp = polynomial_mutation(g.hp, rng)
    return repair(g, rng)  # make sure at least 2 features are still on
