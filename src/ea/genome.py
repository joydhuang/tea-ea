"""Mixed-type chromosome: [learner_id | hyperparameter genes | feature mask] (Plan §5.1)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models.registry import LEARNERS, N_HP, decode


@dataclass
class Genome:
    learner: int
    hp: np.ndarray            # N_HP reals in [0, 1]
    mask: np.ndarray          # bool per candidate feature
    fitness: dict = field(default=None, repr=False, compare=False)

    def copy(self) -> "Genome":
        return Genome(int(self.learner), self.hp.copy(), self.mask.copy())

    @property
    def n_features(self) -> int:
        return int(self.mask.sum())

    def params(self) -> dict:
        return decode(self.learner, self.hp)

    def key(self) -> str:
        """Cache key: decoded hyperparameters (rounded) + feature bits.  Two genomes that
        decode to the same model share a fitness evaluation."""
        p = self.params()
        ps = ",".join(f"{k}={_round(v)}" for k, v in sorted(p.items()))
        bits = "".join("1" if b else "0" for b in self.mask)
        return f"{LEARNERS[self.learner]}|{ps}|{bits}"

    def describe(self, feature_names) -> str:
        feats = [f for f, m in zip(feature_names, self.mask) if m]
        return f"{LEARNERS[self.learner]} {self.params()} features={feats}"

    def to_dict(self) -> dict:
        return {"learner": int(self.learner), "hp": [float(x) for x in self.hp],
                "mask": [bool(x) for x in self.mask]}

    @classmethod
    def from_dict(cls, d) -> "Genome":
        return cls(int(d["learner"]), np.asarray(d["hp"], float), np.asarray(d["mask"], bool))


def _round(v):
    if isinstance(v, float):
        return float(f"{v:.3g}")
    return v


def random_genome(rng: np.random.Generator, n_features: int, learners=None) -> Genome:
    learners = list(range(len(LEARNERS))) if learners is None else learners
    p_on = rng.uniform(0.1, 0.9)
    mask = rng.random(n_features) < p_on
    g = Genome(int(rng.choice(learners)), rng.random(N_HP), mask)
    return repair(g, rng)


def repair(g: Genome, rng: np.random.Generator, min_features: int = 2) -> Genome:
    """Require at least `min_features` features (Plan §5.3)."""
    while g.mask.sum() < min_features:
        off = np.where(~g.mask)[0]
        g.mask[rng.choice(off)] = True
    g.hp = np.clip(g.hp, 0.0, 1.0)
    return g
