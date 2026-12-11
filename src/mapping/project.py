"""Project fitted models onto raster stacks for candidate regions (Plan §7)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineer import FEATURES, LABELS
from src.features.extract import stack_window, valid_mask
from src.interpret.shap_analysis import shap_for_rows
from src.mapping.mess import mess
from src.models.final import FittedModel


def project_region(bbox, species: FittedModel, variety: FittedModel | None, train_df: pd.DataFrame,
                   limiting: bool = True, max_limiting_cells: int = 1500, seed: int = 0) -> dict:
    """Suitability, binary suitability, variety recommendation, MESS and limiting factor
    for every grid cell inside bbox.  Returns a dict of 2-D arrays plus a cell table."""
    df, shape = stack_window(bbox)
    ok = valid_mask(df)
    cells = df[ok].copy()
    out = {"shape": shape, "bbox": bbox}

    suit = np.full(len(df), np.nan)
    suit[ok] = species.predict(cells)
    cells["suitability"] = suit[ok]
    cells["suitable"] = cells.suitability >= species.threshold

    # MESS against the training presences + background, on the species model's features
    m, which = mess(train_df, cells, species.features)
    cells["mess"] = m
    cells["mess_var"] = [species.features[i] for i in which]

    if variety is not None:
        p_assam = variety.predict(cells)
        cells["p_assamica"] = p_assam
        cells["variety"] = np.select(
            [~cells.suitable, p_assam >= 0.6, p_assam <= 0.4],
            ["neither", "assamica", "sinensis"], default="both")

    if limiting:
        # near-suitable = within 50% of the threshold; the most negative local SHAP value
        # names the variable holding suitability down
        near = cells[(cells.suitability >= 0.5 * species.threshold)]
        if len(near) > max_limiting_cells:
            near = near.sample(max_limiting_cells, random_state=seed)
        if len(near):
            sv = shap_for_rows(species, near, train_df, seed=seed)
            cells.loc[near.index, "limiting"] = sv.idxmin(axis=1)
            cells.loc[near.index, "limiting_shap"] = sv.min(axis=1)

    for col in ["suitability", "mess"] + (["p_assamica"] if variety is not None else []):
        a = np.full(len(df), np.nan)
        a[ok] = cells[col].values
        out[col] = a.reshape(shape)
    out["cells"] = cells
    return out


def region_summary(name: str, res: dict, cell_km2: float = 85.0) -> dict:
    c = res["cells"]
    s = {"region": name, "cells": len(c), "mean_suitability": c.suitability.mean(),
         "suitable_cells": int(c.suitable.sum()), "suitable_pct": 100 * c.suitable.mean(),
         "suitable_km2_approx": int(c.suitable.sum() * cell_km2),
         "extrapolation_pct": 100 * (c.mess < 0).mean(),
         "suitable_and_reliable": int((c.suitable & (c.mess >= 0)).sum())}
    if "variety" in c:
        vc = c[c.suitable].variety.value_counts()
        for v in ("assamica", "sinensis", "both"):
            s[f"{v}_cells"] = int(vc.get(v, 0))
    if "limiting" in c:
        lim = c.limiting.dropna()
        s["top_limiting_factor"] = LABELS.get(lim.mode().iloc[0], lim.mode().iloc[0]) if len(lim) else None
    return s
