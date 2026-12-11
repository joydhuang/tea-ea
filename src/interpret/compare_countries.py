"""China vs India: cross-transfer and niche overlap (Plan §6.4)."""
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
    genome), column = country it is tested on.  Diagonal = spatial CV within the country."""
    out = pd.DataFrame(index=list(genomes), columns=list(data), dtype=float)
    for tr_c, g in genomes.items():
        dtr = data[tr_c]
        for te_c, dte in data.items():
            if te_c == tr_c:
                Xs = dtr[[f for f, m in zip(feature_names, g.mask) if m]].to_numpy(np.float32)
                oof, aucs = cv_predict(g.learner, g.hp, Xs, dtr.y.values, dtr.fold.values)
                out.loc[tr_c, te_c] = np.nanmean(aucs)
            else:
                fm = FittedModel(g, feature_names).fit(dtr, dtr.y.values)
                out.loc[tr_c, te_c] = safe_auc(dte.y.values, fm.predict(dte))
    return out


def _occupancy(scores_occ, scores_env, gx, gy):
    pos = np.vstack([gx.ravel(), gy.ravel()])
    occ = gaussian_kde(scores_occ.T)(pos).reshape(gx.shape)
    env = gaussian_kde(scores_env.T)(pos).reshape(gx.shape)
    occ /= occ.max()
    env /= env.max()
    z = np.where(env > 1e-3, occ / np.maximum(env, 1e-3), 0)
    z = z / z.max()
    z[env <= 1e-3] = 0
    return z, env


def schoener_d(z1, z2):
    p1, p2 = z1 / z1.sum(), z2 / z2.sum()
    return 1 - 0.5 * np.abs(p1 - p2).sum()


def niche_overlap(df: pd.DataFrame, features, a: str = "CN", b: str = "IN", n_grid: int = 100,
                  n_perm: int = 100, seed: int = 0) -> dict:
    """PCA-env niche overlap (Broennimann et al. 2012).  Environment = background + presences of
    both countries; occupancy = kernel density of presences corrected for environment
    availability.  Returns Schoener's D, an equivalency-test p-value and the grids for plots."""
    rng = np.random.default_rng(seed)
    sub = df[df.country.isin([a, b])].dropna(subset=features)
    Z = StandardScaler().fit_transform(sub[features])
    pca = PCA(2).fit(Z)
    S = pca.transform(Z)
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
    p = (np.sum(null <= D) + 1) / (n_perm + 1)
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2"])
    return {"D": float(D), "p_equivalency": float(p), "null": null, "z_a": za, "z_b": zb,
            "env_a": env_a, "env_b": env_b, "gx": gx, "gy": gy, "explained": pca.explained_variance_ratio_,
            "loadings": loadings, "scores_a": pa, "scores_b": pb}


def compare_rankings(importances: dict) -> pd.DataFrame:
    """Side-by-side importance table with ranks, e.g. {'CN': series, 'IN': series}."""
    df = pd.DataFrame(importances).fillna(0)
    for c in list(importances):
        df[f"rank_{c}"] = df[c].rank(ascending=False).astype(int)
    return df.sort_values(list(importances)[0], ascending=False)
