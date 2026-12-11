"""Train a chosen genome on all training data and wrap it for prediction on DataFrames."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ea.fitness import max_tss
from src.ea.genome import Genome
from src.models import registry
from src.models.spatial_cv import iter_folds


class FittedModel:
    def __init__(self, genome: Genome, feature_names, seed: int = 0):
        self.genome = genome
        self.all_features = list(feature_names)
        self.features = [f for f, m in zip(feature_names, genome.mask) if m]
        self.seed = seed
        self.model = None
        self.threshold = 0.5

    @property
    def learner(self):
        return registry.LEARNERS[self.genome.learner]

    def fit(self, df: pd.DataFrame, y, folds=None):
        X = df[self.features].to_numpy(np.float32)
        y = np.asarray(y)
        # threshold at max-TSS on out-of-fold predictions (Plan §7), if folds are given
        if folds is not None:
            oof = np.full(len(y), np.nan)
            for _, tr, te in iter_folds(np.asarray(folds)):
                m = registry.fit(registry.build(self.genome.learner, self.genome.hp, self.seed),
                                 X[tr], y[tr], self.genome.learner, self.seed)
                oof[te] = registry.score(m, X[te])
            ok = ~np.isnan(oof)
            _, self.threshold = max_tss(y[ok], oof[ok])
        self.model = registry.fit(registry.build(self.genome.learner, self.genome.hp, self.seed, n_jobs=-1),
                                  X, y, self.genome.learner, self.seed)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return registry.score(self.model, df[self.features].to_numpy(np.float32))

    def predict_array(self, X: np.ndarray) -> np.ndarray:
        return registry.score(self.model, np.asarray(X, np.float32))

    def describe(self) -> dict:
        return {"learner": self.learner, "params": self.genome.params(), "features": self.features,
                "threshold": float(self.threshold)}


def save_genome(g: Genome, path, extra=None):
    with open(path, "w") as f:
        json.dump({**g.to_dict(), **(extra or {})}, f, indent=2, default=str)


def load_genome(path) -> Genome:
    with open(path) as f:
        return Genome.from_dict(json.load(f))
