"""China vs India: cross-transfer and niche overlap (Plan §6.4).

Two questions about whether tea grows under "the same conditions" in both countries:

1. Cross-transfer: train a model on China, test it on India (and vice versa).
   If a China model predicts India well, India's tea conditions look like China's.

2. Niche overlap: compare the climate/soil conditions each country's tea
   occupies directly, without a model. Schoener's D runs from 0 (no overlap)
   to 1 (identical niches). Method: Broennimann et al. (2012),
   https://doi.org/10.1111/j.1466-8238.2011.00698.x
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.ea.fitness import cv_predict, safe_auc
from src.models.final import FittedModel


def cross_transfer(genomes: dict, data: dict, feature_names) -> pd.DataFrame:
    """AUC matrix: row = country the model was trained on (with that country's EA-chosen
    genome), column = country it is tested on.  Diagonal = spatial CV within the country.

    genomes = {"CN": genome, "IN": genome}; data = {"CN": china_rows, "IN": india_rows}.
    """
    out = pd.DataFrame(index=list(genomes), columns=list(data), dtype=float)
    for tr_c, g in genomes.items():
        dtr = data[tr_c]
        for te_c, dte in data.items():
            if te_c == tr_c:
                # Same country: testing on its own training rows would be cheating, so use spatial CV
                Xs = dtr[[f for f, m in zip(feature_names, g.mask) if m]].to_numpy(np.float32)
                oof, aucs = cv_predict(g.learner, g.hp, Xs, dtr.y.values, dtr.fold.values)
                out.loc[tr_c, te_c] = np.nanmean(aucs)
            else:
                # Other country: train on all of tr_c, test on all of te_c
                fm = FittedModel(g, feature_names).fit(dtr, dtr.y.values)
                out.loc[tr_c, te_c] = safe_auc(dte.y.values, fm.predict(dte))
    return out


def _occupancy(scores_occ, scores_env, gx, gy):
    """How densely tea occupies each part of environmental space, corrected for availability.

    gaussian_kde = a smoothed histogram (kernel density estimate) in 2-D.
    occ = density of tea records; env = density of all available conditions.
    Dividing occ by env answers "given this condition exists, how often is tea there?",
    so a country with lots of, say, hot lowland doesn't look like tea prefers hot lowland.
    """
    pos = np.vstack([gx.ravel(), gy.ravel()])
    occ = gaussian_kde(scores_occ.T)(pos).reshape(gx.shape)
    env = gaussian_kde(scores_env.T)(pos).reshape(gx.shape)
    occ /= occ.max()
    env /= env.max()
    z = np.where(env > 1e-3, occ / np.maximum(env, 1e-3), 0)  # avoid dividing by ~0
    z = z / z.max()
    z[env <= 1e-3] = 0  # conditions that don't exist in the country can't be occupied
    return z, env


def schoener_d(z1, z2):
    """Schoener's D = 1 - half the total difference between two normalised density grids."""
    p1, p2 = z1 / z1.sum(), z2 / z2.sum()
    return 1 - 0.5 * np.abs(p1 - p2).sum()


def niche_overlap(df: pd.DataFrame, features, a: str = "CN", b: str = "IN", n_grid: int = 100,
                  n_perm: int = 100, seed: int = 0) -> dict:
    """PCA-env niche overlap (Broennimann et al. 2012).  Environment = background + presences of
    both countries; occupancy = kernel density of presences corrected for environment
    availability.  Returns Schoener's D, an equivalency-test p-value and the grids for plots.

    Steps:
    1. PCA squeezes the many (correlated) features into 2 summary axes, PC1 and PC2,
       so the environment can be drawn as a 2-D map. (StatQuest PCA video:
       https://www.youtube.com/watch?v=FgakZw6K1QQ)
    2. Estimate each country's occupancy on that 2-D grid and compute D.
    3. Permutation test: shuffle which records are "China" and which are "India"
       many times, recomputing D each time. If the real D is lower than almost all
       shuffled Ds, the two niches are significantly *different* (not equivalent).
    """
    rng = np.random.default_rng(seed)
    sub = df[df.country.isin([a, b])].dropna(subset=features)
    Z = StandardScaler().fit_transform(sub[features])  # PCA needs features on the same scale
    pca = PCA(2).fit(Z)
    S = pca.transform(Z)  # every row's (PC1, PC2) coordinates
    lo, hi = S.min(0), S.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n_grid), np.linspace(lo[1], hi[1], n_grid))
    is_a = (sub.country == a).values
    pres = (sub.y == 1).values
    za, env_a = _occupancy(S[is_a & pres], S[is_a], gx, gy)
    zb, env_b = _occupancy(S[~is_a & pres], S[~is_a], gx, gy)
    D = schoener_d(za, zb)

    # niche equivalency test: shuffle country labels among presences (coarser grid for speed)
    pa, pb = S[is_a & pres], S[~is_a & pres]
    allp = np.vstack([pa, pb])
    gx2, gy2 = np.meshgrid(np.linspace(lo[0], hi[0], 40), np.linspace(lo[1], hi[1], 40))
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(allp))
        z1, _ = _occupancy(allp[perm[:len(pa)]], S[is_a], gx2, gy2)
        z2, _ = _occupancy(allp[perm[len(pa):]], S[~is_a], gx2, gy2)
        null.append(schoener_d(z1, z2))
    null = np.array(null)
    # p-value: share of shuffles with D as low as the real one (+1s avoid p = 0)
    p = (np.sum(null <= D) + 1) / (n_perm + 1)
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2"])
    return {"D": float(D), "p_equivalency": float(p), "null": null, "z_a": za, "z_b": zb,
            "env_a": env_a, "env_b": env_b, "gx": gx, "gy": gy, "explained": pca.explained_variance_ratio_,
            "loadings": loadings, "scores_a": pa, "scores_b": pb}


def compare_rankings(importances: dict) -> pd.DataFrame:
    """Side-by-side importance table with ranks, e.g. {'CN': series, 'IN': series}."""
    df = pd.DataFrame(importances).fillna(0)
    for c in list(importances):
        df[f"rank_{c}"] = df[c].rank(ascending=False).astype(int)  # 1 = most important
    return df.sort_values(list(importances)[0], ascending=False)
