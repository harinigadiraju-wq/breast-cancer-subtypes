"""Exploratory figures for the Data Sets section.

Usage: python explore.py <processed_dir> <fig_dir>
Makes: fig_class_counts.png, fig_pca_tcga.png, and prints summary stats.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import plot_style as ps
from plot_style import plt

proc, figdir = sys.argv[1], sys.argv[2]
os.makedirs(figdir, exist_ok=True)
ps.setup()

t_expr = pd.read_parquet(os.path.join(proc, "tcga_expr.parquet"))
t_lab = pd.read_csv(os.path.join(proc, "tcga_labels.csv"), index_col=0)
m_lab = pd.read_csv(os.path.join(proc, "metabric_labels.csv"), index_col=0)

# ---- class counts ----
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
for ax, (name, lab) in zip(axes, [("TCGA-BRCA (n = %d)" % len(t_lab), t_lab), ("METABRIC (n = %d)" % len(m_lab), m_lab)]):
    counts = lab["subtype"].value_counts().reindex(ps.SUBTYPES)
    x = np.arange(len(counts))
    ax.bar(x, counts.values, width=0.7, color=[ps.SUBTYPE_COLORS[s] for s in counts.index], edgecolor="white", lw=1)
    for xi, c in zip(x, counts.values):
        ax.text(xi, c + counts.max() * 0.02, f"{c}\n({100 * c / counts.sum():.0f}%)", ha="center", va="bottom",
                fontsize=7.5, color=ps.TEXT)
    ax.set_xticks(x, [ps.SUBTYPE_NAMES[s].replace("-", "-\n") if s == "Her2" else ps.SUBTYPE_NAMES[s] for s in counts.index], fontsize=7.5)
    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_title(name, color=ps.TEXT)
    ax.set_ylabel("Tumors")
    ps.ygrid(ax)
plt.tight_layout()
plt.savefig(os.path.join(figdir, "fig_class_counts.png"))
plt.close()

# ---- PCA of TCGA (top 2,000 most variable genes, z-scored) ----
expressed = t_expr.loc[:, (t_expr > 1).mean() >= 0.2]
top = expressed.var().sort_values(ascending=False).index[:2000]
X = expressed[top].values
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
pca = PCA(n_components=10, random_state=0).fit(X)
Z = pca.transform(X)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
for s in ps.SUBTYPES:
    m = (t_lab.loc[expressed.index, "subtype"] == s).values
    ax.scatter(Z[m, 0], Z[m, 1], s=10, color=ps.SUBTYPE_COLORS[s], edgecolor="white", lw=0.3,
               label=f"{ps.SUBTYPE_NAMES[s]} ({m.sum()})", alpha=0.9)
ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% of variance)")
ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% of variance)")
ax.legend(fontsize=7.5, loc="best", markerscale=1.6, handletextpad=0.2)
plt.savefig(os.path.join(figdir, "fig_pca_tcga.png"))
plt.close()

print(f"TCGA genes after expression filter: {expressed.shape[1]} (of {t_expr.shape[1]})")
print("PCA variance explained, first 10 PCs:", np.round(pca.explained_variance_ratio_, 3).tolist())
print(f"TCGA expression range: {t_expr.values.min():.2f} to {t_expr.values.max():.2f}, median {np.median(t_expr.values):.2f}")
