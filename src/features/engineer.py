"""Candidate predictors and agronomy-derived features (Plan §4, Phase 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

BIO_NAMES = {
    "bio1": "Annual mean temperature (°C)",
    "bio2": "Mean diurnal range (°C)",
    "bio3": "Isothermality",
    "bio4": "Temperature seasonality",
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
    "bio15": "Precipitation seasonality (CV)",
    "bio16": "Precipitation of wettest quarter (mm)",
    "bio17": "Precipitation of driest quarter (mm)",
    "bio18": "Precipitation of warmest quarter (mm)",
    "bio19": "Precipitation of coldest quarter (mm)",
}
SOIL = ["soil_ph", "soil_soc", "soil_n", "soil_cec", "soil_clay", "soil_sand", "soil_silt",
        "soil_bdod", "soil_cfvo"]
TOPO = ["elev", "slope"]
RASTER_LAYERS = list(BIO_NAMES) + SOIL + TOPO + ["frost_months"]
DERIVED = ["ph_dev5", "rain_deficit"]
FEATURES = RASTER_LAYERS + DERIVED

LABELS = {**BIO_NAMES,
          "soil_ph": "Soil pH (H2O)", "soil_soc": "Soil organic carbon (g/kg)",
          "soil_n": "Soil nitrogen (g/kg)", "soil_cec": "Soil CEC (cmol/kg)",
          "soil_clay": "Clay (%)", "soil_sand": "Sand (%)", "soil_silt": "Silt (%)",
          "soil_bdod": "Bulk density (g/cm3)", "soil_cfvo": "Coarse fragments (%)",
          "elev": "Elevation (m)", "slope": "Slope (°)", "frost_months": "Months with Tmin < 0 °C",
          "ph_dev5": "|pH − 5|", "rain_deficit": "Rain deficit below 1200 mm"}

TEMPERATURE = [f"bio{i}" for i in range(1, 12)] + ["frost_months"]
PRECIP = [f"bio{i}" for i in range(12, 20)] + ["rain_deficit"]
GROUPS = {"temperature": TEMPERATURE, "precipitation": PRECIP,
          "soil": SOIL + ["ph_dev5"], "topography": TOPO}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Tea agronomy: acidic soil (pH 4.5-5.5), >1200 mm rain/yr, no hard frost."""
    df = df.copy()
    df["ph_dev5"] = (df["soil_ph"] - 5.0).abs()
    df["rain_deficit"] = np.maximum(0.0, 1200.0 - df["bio12"])
    return df


def collinearity(df: pd.DataFrame, thr: float = 0.8):
    """Pairs with |r| > thr and variance-inflation factors (reported, not used for pruning)."""
    X = df[FEATURES].astype(float)
    r = X.corr()
    pairs = [(a, b, r.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
             if abs(r.loc[a, b]) > thr]
    Z = ((X - X.mean()) / X.std()).fillna(0).values
    vif = {}
    for j, f in enumerate(FEATURES):
        others = np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, Z[:, j], rcond=None)
        resid = Z[:, j] - others @ beta
        r2 = 1 - resid.var() / max(Z[:, j].var(), 1e-12)
        vif[f] = 1 / max(1 - r2, 1e-6)
    return (pd.DataFrame(pairs, columns=["a", "b", "r"]).sort_values("r", key=abs, ascending=False),
            pd.Series(vif).sort_values(ascending=False))
