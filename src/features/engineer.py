"""Candidate predictors and agronomy-derived features (Plan §4, Phase 2).

A *feature* (or predictor) is one column the model can use to decide "could tea
grow here?". We start with 33 candidates: 19 climate, 9 soil, 2 terrain, frost,
and 2 features we built from what tea growers already know. The evolutionary
algorithm later decides which of the 33 are actually worth using.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The 19 WorldClim bioclimatic variables (https://www.worldclim.org/data/bioclim.html).
# A "quarter" is any 3 consecutive months, e.g. the "wettest quarter" is the rainiest 3 months.
BIO_NAMES = {
    "bio1": "Annual mean temperature (°C)",
    "bio2": "Mean diurnal range (°C)",          # average day-night temperature swing
    "bio3": "Isothermality",                    # day-night swing relative to summer-winter swing
    "bio4": "Temperature seasonality",          # how different summer and winter are
    "bio5": "Max temperature of warmest month (°C)",
    "bio6": "Min temperature of coldest month (°C)",
    "bio7": "Temperature annual range (°C)",
    "bio8": "Mean temperature of wettest quarter (°C)",
    "bio9": "Mean temperature of driest quarter (°C)",
    "bio10": "Mean temperature of warmest quarter (°C)",
    "bio11": "Mean temperature of coldest quarter (°C)",
    "bio12": "Annual precipitation (mm)",
    "bio13": "Precipitation of wettest month (mm)",
    "bio14": "Precipitation of driest month (mm)",
    "bio15": "Precipitation seasonality (CV)",  # CV = coefficient of variation of monthly rain
    "bio16": "Precipitation of wettest quarter (mm)",
    "bio17": "Precipitation of driest quarter (mm)",
    "bio18": "Precipitation of warmest quarter (mm)",
    "bio19": "Precipitation of coldest quarter (mm)",
}
SOIL = ["soil_ph", "soil_soc", "soil_n", "soil_cec", "soil_clay", "soil_sand", "soil_silt",
        "soil_bdod", "soil_cfvo"]   # see src/data/soilgrids.py for what each one means
TOPO = ["elev", "slope"]
RASTER_LAYERS = list(BIO_NAMES) + SOIL + TOPO + ["frost_months"]  # read straight from map layers
DERIVED = ["ph_dev5", "rain_deficit"]                              # computed from other columns
FEATURES = RASTER_LAYERS + DERIVED  # all 33 candidates, in a fixed order the genome relies on

# Readable names for plot labels. {**a, ...} merges dictionaries.
LABELS = {**BIO_NAMES,
          "soil_ph": "Soil pH (H2O)", "soil_soc": "Soil organic carbon (g/kg)",
          "soil_n": "Soil nitrogen (g/kg)", "soil_cec": "Soil CEC (cmol/kg)",
          "soil_clay": "Clay (%)", "soil_sand": "Sand (%)", "soil_silt": "Silt (%)",
          "soil_bdod": "Bulk density (g/cm3)", "soil_cfvo": "Coarse fragments (%)",
          "elev": "Elevation (m)", "slope": "Slope (°)", "frost_months": "Months with Tmin < 0 °C",
          "ph_dev5": "|pH − 5|", "rain_deficit": "Rain deficit below 1200 mm"}

# Groups of related features. Many are strongly correlated (a hot place in summer is
# usually hot all year), so some analyses ask "how much does *temperature* matter?"
# instead of crediting one bio variable.
TEMPERATURE = [f"bio{i}" for i in range(1, 12)] + ["frost_months"]
PRECIP = [f"bio{i}" for i in range(12, 20)] + ["rain_deficit"]
GROUPS = {"temperature": TEMPERATURE, "precipitation": PRECIP,
          "soil": SOIL + ["ph_dev5"], "topography": TOPO}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}  # reverse lookup: feature -> group


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Tea agronomy: acidic soil (pH 4.5-5.5), >1200 mm rain/yr, no hard frost.

    These turn growers' rules of thumb into numbers a model can use directly:
    - ph_dev5: how far soil pH is from 5 (0 = ideal; tea dislikes both very
      acidic and neutral/alkaline soil, which a straight-line model can't see in raw pH).
    - rain_deficit: how many mm short of 1200 mm/yr a place is (0 if it's wet enough).
    """
    df = df.copy()  # don't modify the caller's table
    df["ph_dev5"] = (df["soil_ph"] - 5.0).abs()
    df["rain_deficit"] = np.maximum(0.0, 1200.0 - df["bio12"])
    return df


def collinearity(df: pd.DataFrame, thr: float = 0.8):
    """Pairs with |r| > thr and variance-inflation factors (reported, not used for pruning).

    Collinearity = features that carry almost the same information. It makes
    "which feature matters?" questions slippery. VIF (variance inflation factor)
    asks: how well can the other features predict this one? VIF = 1 / (1 - R^2);
    above ~10 is usually called severe.
    Explainer: https://www.statology.org/how-to-calculate-vif-in-python/
    """
    X = df[FEATURES].astype(float)
    r = X.corr()  # Pearson correlation between every pair of columns
    pairs = [(a, b, r.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
             if abs(r.loc[a, b]) > thr]
    # Standardise (z-scores) so every column has mean 0 and sd 1
    Z = ((X - X.mean()) / X.std()).fillna(0).values
    vif = {}
    for j, f in enumerate(FEATURES):
        # Regress feature j on all the other features with least squares, then compute R^2
        others = np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, Z[:, j], rcond=None)
        resid = Z[:, j] - others @ beta
        r2 = 1 - resid.var() / max(Z[:, j].var(), 1e-12)
        vif[f] = 1 / max(1 - r2, 1e-6)  # the max(...) avoids dividing by zero
    return (pd.DataFrame(pairs, columns=["a", "b", "r"]).sort_values("r", key=abs, ascending=False),
            pd.Series(vif).sort_values(ascending=False))
