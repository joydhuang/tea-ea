"""Variation operators (Plan §5.3)."""
from __future__ import annotations

import numpy as np

from src.ea.genome import Genome, repair
from src.models.registry import LEARNERS, N_HP


def sbx(a: np.ndarray, b: np.ndarray, rng, eta: float = 15.0, p_gene: float = 0.5):
    """Simulated binary crossover on [0,1]-bounded reals (Deb & Agrawal 1995)."""
    c1, c2 = a.copy(), b.copy()
    for i in range(len(a)):
        if rng.random() > p_gene or abs(a[i] - b[i]) < 1e-12:
            continue
        x1, x2 = min(a[i], b[i]), max(a[i], b[i])
        u = rng.random()
        beta = 1.0 + 2.0 * min(x1, 1 - x2) / (x2 - x1)
        alpha = 2.0 - beta ** -(eta + 1)
        bq = (u * alpha) ** (1 / (eta + 1)) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / (eta + 1))
        y1 = 0.5 * ((x1 + x2) - bq * (x2 - x1))
        y2 = 0.5 * ((x1 + x2) + bq * (x2 - x1))
        y1, y2 = np.clip([y1, y2], 0, 1)
        if rng.random() < 0.5:
            y1, y2 = y2, y1
        c1[i], c2[i] = y1, y2
    return c1, c2


def polynomial_mutation(x: np.ndarray, rng, eta: float = 20.0, p_gene: float | None = None):
    p_gene = 1.0 / len(x) if p_gene is None else p_gene
    y = x.copy()
    for i in range(len(x)):
        if rng.random() >= p_gene:
            continue
        u = rng.random()
        d1, d2 = y[i], 1 - y[i]
        if u < 0.5:
            dq = (2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)) ** (1 / (eta + 1)) - 1
        else:
            dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)) ** (1 / (eta + 1))
        y[i] = np.clip(y[i] + dq, 0, 1)
    return y


def crossover(p1: Genome, p2: Genome, rng) -> tuple[Genome, Genome]:
    """Uniform crossover on the mask; SBX on hyperparameters when the learners match,
    otherwise each child inherits one parent's learner *and* its hyperparameter block."""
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
    g = g.copy()
    n = len(g.mask)
    p_bit = 1.0 / n if p_bit is None else p_bit
    flip = rng.random(n) < p_bit
    g.mask = np.where(flip, ~g.mask, g.mask)
    if rng.random() < p_learner:
        choices = [i for i in range(len(LEARNERS)) if i != g.learner]
        g.learner = int(rng.choice(choices))
        g.hp = rng.random(N_HP)          # learner switch re-samples hyperparameters
    else:
        g.hp = polynomial_mutation(g.hp, rng)
    return repair(g, rng)
