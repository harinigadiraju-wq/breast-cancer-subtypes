"""Draw the pipeline block diagram (Figure 3 of the report).

Usage: python make_pipeline_figure.py <output.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig = plt.figure(figsize=(10, 4.4), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")

INK = "#1f2933"
MUTED = "#52606d"
FILL = {"data": "#e8eef6", "prep": "#eef2ea", "unsup": "#fbf0e4", "sup": "#f3eaf4", "eval": "#f1f1f1"}
EDGE = {"data": "#4a6fa5", "prep": "#5f7f4f", "unsup": "#b7793a", "sup": "#8a5a92", "eval": "#6b6b6b"}


def box(x, y, w, h, kind, title, lines):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=9.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.0, "\n".join(lines), ha="center", va="top", fontsize=7.8,
            color=MUTED, linespacing=1.45)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.3, color="#3e4c59", shrinkA=0, shrinkB=0))


# Column 1: data
box(1, 18, 17, 24, "data", "1. Input data",
    ["TCGA-BRCA RNA-seq", "(981 labeled tumors,", "~20k genes)", "METABRIC microarray", "(1,756 labeled tumors)", "PAM50 subtype labels"])
# Column 2: preprocessing
box(22.5, 18, 19, 24, "prep", "2. Preprocessing",
    ["log2(x+1); drop low-", "expressed genes", "Top-variance gene filter", "(fit on training data only)", "Per-gene z-score", "PCA (viz + features)"])
# Column 3 top: unsupervised
box(46.5, 35, 28, 22, "unsup", "3a. Unsupervised: clustering",
    ["k-means (own NumPy code,", "checked vs. scikit-learn)", "Hierarchical (Ward / average,", "correlation distance)", "Gaussian mixture (EM)"])
# Column 3 bottom: supervised
box(46.5, 3, 28, 22, "sup", "3b. Supervised: classification",
    ["Majority class; nearest centroid", "k-nearest neighbors", "Multinomial logistic regression", "(L2 and L1 / lasso)", "Neural net (MLP, PyTorch)"])
# Column 4: evaluation
box(79, 9, 20, 42, "eval", "4. Evaluation",
    ["Clusters vs. PAM50:", "ARI, NMI, silhouette", "", "Classifiers: macro-F1,", "balanced accuracy,", "confusion matrices", "", "External test", "on METABRIC", "", "Lasso genes vs.", "PAM50 gene list"])

arrow(18.8, 30, 22.1, 30)
arrow(42.3, 35, 46.1, 44)
arrow(42.3, 25, 46.1, 16)
arrow(75.3, 46, 78.6, 40)
arrow(75.3, 14, 78.6, 20)

plt.savefig(sys.argv[1], bbox_inches="tight", facecolor="white", pad_inches=0.05)
print("ok")
