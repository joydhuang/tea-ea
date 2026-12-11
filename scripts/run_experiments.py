"""Phase 4: evolutionary model selection vs baselines, all on the same evaluation budget.

Usage (defaults are the 'quick' configuration used for the results in the repo):
    python scripts/run_experiments.py --budget 300 --pop 30 --seeds 0 1 2
Every method/seed writes results/runs/<scope>/<method>_seed<k>.parquet (one row per unique
model evaluation) and, for the EAs, the final population as JSON.

The --quick flag (budget 60, population 12, 2 seeds, 3,000-row subsample) is what
produced the results in this repo; it takes ~15 minutes on a laptop.

"Scopes" are the separate experiments:
    global   all training data, every method       -> notebooks 03, 04, 06
    CN / IN  China only / India only, NSGA-II      -> notebook 05
    variety  assamica vs sinensis, NSGA-II         -> notebook 06
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import DATA_PROC, RESULTS
from src.ea import baselines, nsga2
from src.ea.fitness import Evaluator
from src.features.engineer import FEATURES
from src.mapping.variety_map import variety_dataset
from src.models.spatial_cv import assign_folds

METHODS = ["NSGA-II", "GA (AUC only)", "Random search", "Grid search", "Optuna TPE"]


def save_run(out_dir, method, seed, ev, pop=None, log=None, extra=None):
    """Save one run: every evaluation (.parquet), the final population (.json), the generation log (.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{method.replace(' ', '_').replace('(', '').replace(')', '')}_seed{seed}"  # safe file name
    h = pd.DataFrame(ev.history)
    h["genome"] = h["genome"].apply(json.dumps)
    h["method"], h["seed"] = method, seed
    h.to_parquet(out_dir / f"{tag}.parquet", index=False)
    if pop is not None:
        with open(out_dir / f"{tag}_pop.json", "w") as f:
            json.dump([{**g.to_dict(), "fitness": {k: v for k, v in g.fitness.items() if k != "genome"}}
                       for g in pop], f, default=float)
    if log is not None:
        pd.DataFrame(log).to_csv(out_dir / f"{tag}_log.csv", index=False)


def run_method(method, X, y, folds, groups, budget, pop_size, seed, n_jobs, objectives):
    """Run one search method with a fresh Evaluator, so each method has its own budget and cache."""
    ev = Evaluator(X, y, folds, FEATURES, groups=groups, n_jobs=n_jobs, seed=seed)
    pop = log = None
    gens = 10_000  # stop on budget
    if method == "NSGA-II":
        pop, log = nsga2.run(ev, objectives, pop_size, gens, budget, seed=seed, verbose=False)
    elif method == "GA (AUC only)":
        # same algorithm, but AUC is the only objective: shows what the 2nd objective adds
        pop, log = nsga2.run(ev, ("auc",), pop_size, gens, budget, seed=seed, verbose=False)
    elif method == "Random search":
        baselines.random_search(ev, budget, seed)
    elif method == "Grid search":
        baselines.grid_search(ev, budget, seed)
    elif method == "Optuna TPE":
        baselines.optuna_tpe(ev, budget, seed)
    return ev, pop, log


def subsample(d, n, seed=0):
    """Keep up to half the rows as presences, fill the rest with background (stratified)."""
    pres, bg = d[d.y == 1], d[d.y == 0]
    n_p = min(len(pres), n // 2)
    n_b = min(len(bg), n - n_p)
    return pd.concat([pres.sample(n_p, random_state=seed),
                      bg.sample(n_b, random_state=seed)]).reset_index(drop=True)


def main():
    # argparse reads options typed after the script name, e.g. --budget 300
    # Tutorial: https://docs.python.org/3/howto/argparse.html
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--scopes", nargs="+", default=["global", "CN", "IN", "variety"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--gap", action="store_true", help="add |AUC_CN - AUC_IN| as a 3rd objective")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="subsample each scope's training table to at most this many rows")
    ap.add_argument("--quick", action="store_true",
                    help="fast preset: budget 60, pop 12, seeds 0 1, max 3000 rows")
    a = ap.parse_args()
    if a.quick:
        a.budget, a.pop, a.seeds = 60, 12, [0, 1]
        a.max_rows = a.max_rows or 3000

    df = pd.read_parquet(DATA_PROC / "dataset.parquet")
    train = df[df.split == "train"].reset_index(drop=True)  # East Africa is never used here
    objectives = ("auc", "n_features", "auc_gap") if a.gap else ("auc", "n_features")

    for scope in a.scopes:
        out_dir = RESULTS / "runs" / scope
        if scope == "global":
            d, methods, seeds = train, a.methods, a.seeds
        elif scope in ("CN", "IN"):
            # separate EA per country (Plan §6.4); folds re-made inside the country
            d = train[train.country == scope].reset_index(drop=True)
            d[["block", "fold"]] = assign_folds(d, 5, 1.0, seed=0).values
            methods, seeds = ["NSGA-II"], a.seeds
        elif scope == "variety":
            d = variety_dataset(df)
            methods, seeds = ["NSGA-II"], a.seeds[:1]
        if a.max_rows and len(d) > a.max_rows:
            d = subsample(d, a.max_rows)
        X, y, folds = d[FEATURES].to_numpy(np.float32), d.y.values, d.fold.values.astype(int)
        print(f"== scope {scope}: n={len(d)} presences={int(y.sum())}")
        # Different seeds = different random starts; repeating runs shows how much results vary
        for seed in seeds:
            for method in methods:
                t0 = time.time()
                ev, pop, log = run_method(method, X, y, folds, d.country.values, a.budget, a.pop,
                                          seed, a.n_jobs, objectives)
                save_run(out_dir, method, seed, ev, pop, log)
                best = max(ev.history, key=lambda r: r["auc"])
                print(f"  {method:15s} seed {seed}: {ev.n_evals} evals, best AUC {best['auc']:.4f} "
                      f"({best['learner']}, {best['n_features']} feats) in {time.time() - t0:.0f}s",
                      flush=True)
        if scope == "global":
            # the "no search at all" reference point
            ev = Evaluator(X, y, folds, FEATURES, groups=d.country.values, n_jobs=1)
            r = baselines.default_rf(ev)
            (out_dir / "default_rf.json").write_text(json.dumps(
                {k: v for k, v in r.items() if k != "genome"}, default=float, indent=2))
            print(f"  Default RF (all features): AUC {r['auc']:.4f}")


if __name__ == "__main__":
    main()
