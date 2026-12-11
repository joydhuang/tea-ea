"""Load experiment runs and choose the final model from the Pareto front.

scripts/run_experiments.py saves one table per (method, seed) in results/runs/<scope>/.
The notebooks use these helpers to read them back and summarise them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import RESULTS
from src.ea.baselines import hypervolume_2d, nondominated
from src.ea.genome import Genome


def load_histories(scope: str = "global") -> pd.DataFrame:
    """Every evaluation from every method and seed, in one table.

    scope = "global" (all training data), "CN" (China only) or "IN" (India only).
    """
    files = sorted((RESULTS / "runs" / scope).glob("*_seed*.parquet"))
    if not files:
        return pd.DataFrame()
    h = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    h["genome"] = h["genome"].apply(json.loads)  # stored as JSON text -> back to a dict
    return h


def load_population(scope: str, method: str = "NSGA-II", seed: int = 0):
    """The final population of one EA run (list of genome dicts)."""
    with open(RESULTS / "runs" / scope / f"{method}_seed{seed}_pop.json") as f:
        return json.load(f)


def summary(h: pd.DataFrame, n_total: int) -> pd.DataFrame:
    """Per method x seed: best AUC (and its TSS / n_features), hypervolume, evals used."""
    rows = []
    for (m, s), g in h.groupby(["method", "seed"]):
        b = g.loc[g.auc.idxmax()]  # the single best model this run found
        rows.append({"method": m, "seed": s, "best_auc": b.auc, "tss_at_best": b.tss,
                     "n_features_at_best": b.n_features, "learner_at_best": b.learner,
                     "hypervolume": hypervolume_2d(g.to_dict("records"), n_total), "evals": len(g)})
    return pd.DataFrame(rows)


def pareto_rows(g: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated (max AUC, min n_features) rows of a history table."""
    P = np.c_[-g.auc.values, g.n_features.values]  # -AUC so both columns are "lower is better"
    nd = g[nondominated(P)].sort_values("n_features")
    return nd.drop_duplicates(subset=["n_features"])


def choose_final(h: pd.DataFrame, tol: float = 0.005) -> pd.Series:
    """Knee rule: the *simplest* Pareto model whose AUC is within `tol` of the best AUC.
    (Simple models generalise better to new regions and are easier to interpret.)

    Why 0.005? Fold-to-fold AUC varies by more than that, so a 0.005 difference is
    within noise; we'd rather have the simpler model. This is a judgement call:
    try tol=0 (always the most accurate) and compare.
    """
    front = pareto_rows(h)
    ok = front[front.auc >= front.auc.max() - tol]
    return ok.sort_values(["n_features", "auc"], ascending=[True, False]).iloc[0]


def genome_of(row) -> Genome:
    return Genome.from_dict(row["genome"] if isinstance(row, (pd.Series, dict)) else row)
