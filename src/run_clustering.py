"""Step 2: clustering experiments on TCGA-BRCA (labels used only for scoring).

Usage: python run_clustering.py <processed_dir> <results_dir> <fig_dir>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

import plot_style as ps
from kmeans import KMeans
from plot_style import plt
from preprocess import GeneFilter, expressed_genes, load, zscore

proc, resdir, figdir = sys.argv[1:4]
os.makedirs(resdir, exist_ok=True)
os.makedirs(figdir, exist_ok=True)
ps.setup()

X_df, y = load(proc, "tcga")
X_df = X_df[expressed_genes(X_df)]
y = y.values


def prep(n_genes):
    return zscore(GeneFilter(n_genes).fit_transform(X_df.values))


X = prep(2000)
Ks = range(2, 11)
out = {}

# ---- 1. own k-means vs scikit-learn, K = 2..10 ----
rows = []
for k in Ks:
    t0 = time.time(); own = KMeans(k, n_init=10, random_state=0).fit(X); t_own = time.time() - t0
    t0 = time.time(); sk = SkKMeans(k, n_init=10, random_state=0).fit(X); t_sk = time.time() - t0
    rows.append(dict(K=k, own_inertia=own.inertia_, sklearn_inertia=sk.inertia_,
                     own_vs_sklearn_ARI=ARI(own.labels_, sk.labels_),
                     silhouette=silhouette_score(X, own.labels_),
                     ARI_vs_PAM50=ARI(y, own.labels_), NMI_vs_PAM50=NMI(y, own.labels_),
                     own_seconds=t_own, sklearn_seconds=t_sk))
    print(f"K={k}: own {own.inertia_:.0f} sk {sk.inertia_:.0f} agree ARI {rows[-1]['own_vs_sklearn_ARI']:.3f} "
          f"sil {rows[-1]['silhouette']:.3f} ARI {rows[-1]['ARI_vs_PAM50']:.3f}")
km = pd.DataFrame(rows)
km.to_csv(os.path.join(resdir, "clustering_kmeans_by_K.csv"), index=False)

# ---- 2. GMM on top principal components, number of components by BIC ----
Z = PCA(n_components=20, random_state=0).fit_transform(X)
bic = []
for k in Ks:
    g = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=0).fit(Z)
    bic.append(dict(K=k, BIC=g.bic(Z), ARI_vs_PAM50=ARI(y, g.predict(Z))))
bic = pd.DataFrame(bic)
bic.to_csv(os.path.join(resdir, "clustering_gmm_bic.csv"), index=False)
best_gmm_k = int(bic.loc[bic.BIC.idxmin(), "K"])
print("GMM BIC best K:", best_gmm_k)

# ---- 3. all methods at K = 5 (the number of PAM50 subtypes) ----
labels5 = {
    "k-means (own)": KMeans(5, n_init=10, random_state=0).fit(X).labels_,
    "k-means (scikit-learn)": SkKMeans(5, n_init=10, random_state=0).fit(X).labels_,
    "Hierarchical, Ward": fcluster(linkage(X, method="ward"), 5, criterion="maxclust"),
    "Hierarchical, average + correlation": fcluster(linkage(X, method="average", metric="correlation"), 5, criterion="maxclust"),
    "GMM (20 PCs, diagonal)": GaussianMixture(5, covariance_type="diag", n_init=5, random_state=0).fit(Z).predict(Z),
}
methods = pd.DataFrame([dict(method=m, ARI=ARI(y, l), NMI=NMI(y, l),
                             largest_cluster_share=np.bincount(pd.factorize(l)[0]).max() / len(l))
                        for m, l in labels5.items()])
methods.to_csv(os.path.join(resdir, "clustering_methods_K5.csv"), index=False)
print(methods.round(3).to_string())

# ---- 4. stability of own k-means across random seeds ----
seed_labels = [KMeans(5, n_init=10, random_state=s).fit(X).labels_ for s in range(10)]
pair = [ARI(seed_labels[i], seed_labels[j]) for i in range(10) for j in range(i + 1, 10)]
vs = [ARI(y, l) for l in seed_labels]
out["stability"] = dict(mean_pairwise_ARI=float(np.mean(pair)), min_pairwise_ARI=float(np.min(pair)),
                        ARI_vs_PAM50_mean=float(np.mean(vs)), ARI_vs_PAM50_sd=float(np.std(vs)))

# ---- 5. sensitivity to the number of genes ----
genes = []
for g in [100, 500, 1000, 2000, 5000]:
    l = KMeans(5, n_init=10, random_state=0).fit(prep(g)).labels_
    genes.append(dict(n_genes=g, ARI=ARI(y, l), NMI=NMI(y, l)))
genes = pd.DataFrame(genes)
genes.to_csv(os.path.join(resdir, "clustering_by_ngenes.csv"), index=False)

# ---- 6. which subtypes land in which cluster (own k-means, K=5) ----
ct = pd.crosstab(pd.Series(labels5["k-means (own)"], name="cluster"), pd.Series(y, name="PAM50"))[ps.SUBTYPES]
ct = ct.loc[ct.idxmax(axis=0).drop_duplicates().tolist() + [c for c in ct.index if c not in ct.idxmax(axis=0).values]]
ct.index = [f"Cluster {i + 1}" for i in range(len(ct))]
ct.to_csv(os.path.join(resdir, "clustering_contingency_kmeans5.csv"))
out["best_gmm_k_by_bic"] = best_gmm_k
out["best_silhouette_k"] = int(km.loc[km.silhouette.idxmax(), "K"])
out["best_ARI_k"] = int(km.loc[km.ARI_vs_PAM50.idxmax(), "K"])
json.dump(out, open(os.path.join(resdir, "clustering_summary.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
print(ct)

# ---- figures ----
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axes[0]
ax.plot(km.K, km.own_inertia / 1e6, "-o", color=ps.SERIES[0], lw=2, ms=4.5, label="Own k-means")
ax.plot(km.K, km.sklearn_inertia / 1e6, "--", color=ps.SERIES[1], lw=1.5, label="scikit-learn")
ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Within-cluster SS (millions)")
ax.set_title("Elbow curve"); ax.legend(fontsize=7.5); ps.ygrid(ax)
ax = axes[1]
ax.plot(km.K, km.silhouette, "-o", color=ps.SERIES[0], lw=2, ms=4.5, label="Silhouette")
ax.plot(km.K, km.ARI_vs_PAM50, "-s", color=ps.SERIES[2], lw=2, ms=4.5, label="ARI vs. PAM50")
ax.set_xlabel("Number of clusters K"); ax.set_title("Cluster quality by K"); ax.legend(fontsize=7.5)
ax.set_ylim(0, max(km.silhouette.max(), km.ARI_vs_PAM50.max()) * 1.25); ps.ygrid(ax)
plt.tight_layout(); plt.savefig(os.path.join(figdir, "fig_kmeans_by_K.png")); plt.close()

fig, ax = plt.subplots(figsize=(4.4, 2.6))
order = methods.sort_values("ARI")
yy = np.arange(len(order))
ax.barh(yy - 0.18, order.ARI, height=0.34, color=ps.SERIES[0], label="ARI")
ax.barh(yy + 0.18, order.NMI, height=0.34, color=ps.SERIES[1], label="NMI")
for yi, a, n in zip(yy, order.ARI, order.NMI):
    ax.text(a + 0.01, yi - 0.18, f"{a:.2f}", va="center", fontsize=7, color=ps.TEXT)
    ax.text(n + 0.01, yi + 0.18, f"{n:.2f}", va="center", fontsize=7, color=ps.TEXT)
ax.set_yticks(yy, order.method, fontsize=7.5); ax.set_xlim(0, max(order.NMI.max(), order.ARI.max()) * 1.2)
ax.set_xlabel("Agreement with PAM50 labels (1 = perfect)")
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.xaxis.grid(True, color=ps.GRID, lw=0.8); ax.set_axisbelow(True)
plt.savefig(os.path.join(figdir, "fig_clustering_methods.png")); plt.close()

fig, ax = plt.subplots(figsize=(4.2, 2.6))
frac = ct / ct.sum(axis=0)
im = ax.imshow(frac.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        ax.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=7.5,
                color="white" if frac.values[i, j] > 0.55 else ps.TEXT)
ax.set_xticks(range(5), [ps.SUBTYPE_NAMES[s].replace("-", "-\n") for s in ps.SUBTYPES], fontsize=7)
ax.set_yticks(range(len(ct)), ct.index, fontsize=7.5)
ax.set_xlabel("PAM50 subtype"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Share of subtype", fontsize=7); cb.ax.tick_params(labelsize=6.5)
plt.savefig(os.path.join(figdir, "fig_contingency.png")); plt.close()
