"""Shared plot settings so every figure in the report looks the same."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBTYPES = ["LumA", "LumB", "Her2", "Basal", "Normal"]
SUBTYPE_NAMES = {"LumA": "Luminal A", "LumB": "Luminal B", "Her2": "HER2-enriched",
                 "Basal": "Basal-like", "Normal": "Normal-like"}
# Fixed color per subtype (same in every figure).
SUBTYPE_COLORS = {"LumA": "#257de0", "LumB": "#f47230", "Her2": "#00b894",
                  "Basal": "#f2a600", "Normal": "#ee7fac"}
# Method colors for comparison charts.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#1f2933"
MUTED = "#616e7c"
GRID = "#e4e7eb"


def setup():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#9aa5b1", "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
