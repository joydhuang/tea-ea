"""Shared figure style: fixed categorical order, single-hue sequential, recessive axes.

Call plotting.use() at the top of a notebook so every figure looks consistent.
Design choices:
- each method / country / feature group always has the same colour, in every figure;
- maps of a single quantity (suitability) use one colour getting darker;
- light grey axes and grid so the data stands out.
Matplotlib styling guide: https://matplotlib.org/stable/users/explain/customizing.html
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# colour follows the entity, never its rank
METHOD_COLORS = {"NSGA-II": SERIES[0], "GA (AUC only)": SERIES[1], "Random search": SERIES[2],
                 "Grid search": SERIES[3], "Optuna TPE": SERIES[6]}
COUNTRY_COLORS = {"CN": SERIES[0], "IN": SERIES[1]}
GROUP_COLORS = {"temperature": SERIES[1], "precipitation": SERIES[0], "soil": SERIES[3],
                "topography": SERIES[6]}
SUIT_CMAP = "Greens"   # sequential: one hue, light -> dark
DIV_CMAP = "RdBu_r"    # diverging: two hues, neutral midpoint


def use():
    """Apply the project style to all later matplotlib figures (rcParams = global defaults)."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "lines.linewidth": 2,
        "legend.frameon": False, "font.size": 9,
    })


def no_grid(ax):
    """Turn the grid off for one axis (e.g. maps)."""
    ax.grid(False)
    return ax
