"""Train a chosen genome on all training data and wrap it for prediction on DataFrames.

During the search we only *score* genomes with cross-validation. Once the EA has
picked one, FittedModel trains it for real on all training rows so we can make
maps and test it on the East Africa holdout.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ea.fitness import max_tss
from src.ea.genome import Genome
from src.models import registry
from src.models.spatial_cv import iter_folds


class FittedModel:
    """A genome turned into a trained model plus a presence/absence threshold.

    Typical use:
        fm = FittedModel(genome, FEATURES).fit(train_df, train_df.y, folds=train_df.fold)
        suitability = fm.predict(new_df)          # a score between 0 and 1
        suitable = suitability >= fm.threshold    # yes/no map
    """

    def __init__(self, genome: Genome, feature_names, seed: int = 0):
        self.genome = genome
        self.all_features = list(feature_names)
        # The genome's mask says which features are switched on (1) or off (0)
        self.features = [f for f, m in zip(feature_names, genome.mask) if m]
        self.seed = seed
        self.model = None
        self.threshold = 0.5  # replaced by the max-TSS threshold in fit() when folds are given

    @property
    def learner(self):
        """Name of the learner, e.g. 'lightgbm'."""
        return registry.LEARNERS[self.genome.learner]

    def fit(self, df: pd.DataFrame, y, folds=None):
        X = df[self.features].to_numpy(np.float32)
        y = np.asarray(y)
        # threshold at max-TSS on out-of-fold predictions (Plan §7), if folds are given
        # "Out-of-fold" = each row is scored by a model that did NOT train on it, so the
        # threshold isn't tuned on over-confident training predictions.
        if folds is not None:
            oof = np.full(len(y), np.nan)
            for _, tr, te in iter_folds(np.asarray(folds)):
                m = registry.fit(registry.build(self.genome.learner, self.genome.hp, self.seed),
                                 X[tr], y[tr], self.genome.learner, self.seed)
                oof[te] = registry.score(m, X[te])
            ok = ~np.isnan(oof)
            _, self.threshold = max_tss(y[ok], oof[ok])
        # Final model: all training rows, all CPU cores (n_jobs=-1)
        self.model = registry.fit(registry.build(self.genome.learner, self.genome.hp, self.seed, n_jobs=-1),
                                  X, y, self.genome.learner, self.seed)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Suitability score (0-1) for each row of a table that has the feature columns."""
        return registry.score(self.model, df[self.features].to_numpy(np.float32))

    def predict_array(self, X: np.ndarray) -> np.ndarray:
        """Same as predict, for a plain array whose columns are already self.features (used by SHAP)."""
        return registry.score(self.model, np.asarray(X, np.float32))

    def describe(self) -> dict:
        return {"learner": self.learner, "params": self.genome.params(), "features": self.features,
                "threshold": float(self.threshold)}


def save_genome(g: Genome, path, extra=None):
    """Save a genome as readable JSON (results/final_genome.json)."""
    with open(path, "w") as f:
        json.dump({**g.to_dict(), **(extra or {})}, f, indent=2, default=str)


def load_genome(path) -> Genome:
    with open(path) as f:
        return Genome.from_dict(json.load(f))
