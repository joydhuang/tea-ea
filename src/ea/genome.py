"""Mixed-type chromosome: [learner_id | hyperparameter genes | feature mask] (Plan §5.1).

In an evolutionary algorithm (EA), each candidate solution is a *genome*. Ours
describes one complete modelling choice in three parts:

    learner      one integer   which model type (0-5, see registry.LEARNERS)
    hp           4 numbers     the model's settings, each in [0, 1] (decoded in registry.py)
    mask         33 True/False which of the 33 candidate features the model may use

Example: learner=2, hp=[0.4, 0.6, 0.9, 0.1], mask with 15 Trues means
"LightGBM, with these settings, using these 15 features".

"Mixed-type" because the three parts are different kinds of value (a category,
real numbers, bits), so each needs its own crossover and mutation (operators.py).
Intro to genetic algorithms: Mitchell, "An Introduction to Genetic Algorithms" (1998), ch. 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models.registry import LEARNERS, N_HP, decode


# @dataclass writes __init__ and __repr__ for us from the field list below.
# Docs: https://docs.python.org/3/library/dataclasses.html
@dataclass
class Genome:
    learner: int
    hp: np.ndarray            # N_HP reals in [0, 1]
    mask: np.ndarray          # bool per candidate feature
    fitness: dict = field(default=None, repr=False, compare=False)  # filled in by the Evaluator

    def copy(self) -> "Genome":
        """Independent copy (so mutating a child never changes its parent)."""
        return Genome(int(self.learner), self.hp.copy(), self.mask.copy())

    @property
    def n_features(self) -> int:
        """How many features are switched on. This is our second objective (fewer = simpler)."""
        return int(self.mask.sum())

    def params(self) -> dict:
        """Real hyperparameters, e.g. {'learning_rate': 0.05, 'max_depth': 6, ...}."""
        return decode(self.learner, self.hp)

    def key(self) -> str:
        """Cache key: decoded hyperparameters (rounded) + feature bits.  Two genomes that
        decode to the same model share a fitness evaluation.

        Example key: "lightgbm|learning_rate=0.05,max_depth=6,...|0110...1"
        Fitting a model takes seconds, so never fitting the same one twice saves a lot.
        """
        p = self.params()
        ps = ",".join(f"{k}={_round(v)}" for k, v in sorted(p.items()))
        bits = "".join("1" if b else "0" for b in self.mask)
        return f"{LEARNERS[self.learner]}|{ps}|{bits}"

    def describe(self, feature_names) -> str:
        feats = [f for f, m in zip(feature_names, self.mask) if m]
        return f"{LEARNERS[self.learner]} {self.params()} features={feats}"

    def to_dict(self) -> dict:
        """Plain Python types so the genome can be saved as JSON."""
        return {"learner": int(self.learner), "hp": [float(x) for x in self.hp],
                "mask": [bool(x) for x in self.mask]}

    @classmethod
    def from_dict(cls, d) -> "Genome":
        return cls(int(d["learner"]), np.asarray(d["hp"], float), np.asarray(d["mask"], bool))


def _round(v):
    """Round floats to 3 significant figures, so 0.050001 and 0.05 count as the same model."""
    if isinstance(v, float):
        return float(f"{v:.3g}")
    return v


def random_genome(rng: np.random.Generator, n_features: int, learners=None) -> Genome:
    """A random starting genome for the first generation.

    Each genome first picks its own "on" probability between 0.1 and 0.9, so the
    starting population includes both small and large feature sets.
    """
    learners = list(range(len(LEARNERS))) if learners is None else learners
    p_on = rng.uniform(0.1, 0.9)
    mask = rng.random(n_features) < p_on
    g = Genome(int(rng.choice(learners)), rng.random(N_HP), mask)
    return repair(g, rng)


def repair(g: Genome, rng: np.random.Generator, min_features: int = 2) -> Genome:
    """Require at least `min_features` features (Plan §5.3).

    Mutation could switch every feature off, which isn't a usable model, so we
    switch random features back on until there are at least two.
    """
    while g.mask.sum() < min_features:
        off = np.where(~g.mask)[0]
        g.mask[rng.choice(off)] = True
    g.hp = np.clip(g.hp, 0.0, 1.0)
    return g
