"""Export a small data sample and slimmed-down trained models for project.ipynb.

Usage: python export_for_notebook.py <processed_dir> <model_dir> <out_project_dir>

The full pipelines take all 17,652 candidate genes as input, which would make the
notebook's data too large. Each slim model instead stores the names of the genes it
actually uses, plus its scaler and fitted classifier, so the notebook only needs the
expression of those genes. Predictions are checked against the full pipelines.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from preprocess import GeneFilter, load, zscore

proc, model_dir, out = sys.argv[1:4]
os.makedirs(os.path.join(out, "data"), exist_ok=True)
os.makedirs(os.path.join(out, "models"), exist_ok=True)
SEED = 0

# Re-create exactly the same train/test split as run_classification.py
X_all, y_all = load(proc, "tcga")
idx_tr, idx_te = train_test_split(np.asarray(X_all.index, dtype=object), test_size=0.2,
                                  stratify=y_all.to_numpy(dtype=object), random_state=SEED)
cand = joblib.load(os.path.join(model_dir, "candidate_genes.joblib"))
Xte_full = X_all.loc[idx_te, cand]
yte = y_all.loc[idx_te]


def save_expr(df, path):
    """Expression x 1000 as unsigned 16-bit integers (3-decimal precision), compressed."""
    assert df.values.min() >= 0 and df.values.max() < 65.5
    np.savez_compressed(path, values=np.round(df.values * 1000).astype(np.uint16),
                        samples=np.asarray(df.index, dtype=str), genes=np.asarray(df.columns, dtype=str))


def slim(pipeline):
    genes = [cand[i] for i in pipeline.named_steps["genes"].idx_]
    return {"genes": genes, "scaler": pipeline.named_steps["scale"], "model": pipeline.named_steps["model"]}


def slim_predict(m, X):
    return m["model"].predict(m["scaler"].transform(X[m["genes"]].values))


slims = {}
for fname, key in [("logistic_regression_l2.joblib", "logreg_l2"), ("nearest_centroid.joblib", "nearest_centroid"),
                   ("neural_network.joblib", "mlp")]:
    full = joblib.load(os.path.join(model_dir, fname))
    s = slim(full)
    assert (slim_predict(s, Xte_full) == full.predict(Xte_full.values)).all(), key
    slims[key] = s
    joblib.dump(s, os.path.join(out, "models", f"{key}.joblib"), compress=3)
    print(f"{key}: {len(s['genes'])} genes, predictions match the full pipeline")

# The test sample keeps only the genes some model uses (the 2,000-gene sets are inside the 10,000).
genes_needed = sorted(set().union(*[s["genes"] for s in slims.values()]))
sample = Xte_full[genes_needed].astype(np.float32).round(3)
for key, s in slims.items():   # rounding to 3 decimals must not change any prediction
    assert (slim_predict(s, sample) == slim_predict(s, Xte_full)).all(), key
save_expr(sample, os.path.join(out, "data", "tcga_test_sample.npz"))
yte.rename("subtype").to_csv(os.path.join(out, "data", "tcga_test_labels.csv"))

# External models (trained on all of TCGA, top 2,000 shared genes) + a METABRIC sample.
M_all, yM = load(proc, "metabric")
shared = [g for g in cand if g in M_all.columns]
gf = GeneFilter(2000).fit(X_all[shared].values)
ext_genes = [shared[i] for i in gf.idx_]
Zt = zscore(X_all[ext_genes].values)
ext = {"genes": ext_genes, "tcga_mean": X_all[ext_genes].values.mean(0), "tcga_sd": X_all[ext_genes].values.std(0) + 1e-8}
for key, name in [("nearest_centroid", "nearest_centroid.joblib"), ("logreg_l2", "logistic_regression_l2.joblib")]:
    ext[key] = clone(joblib.load(os.path.join(model_dir, name)).named_steps["model"]).fit(Zt, y_all.to_numpy(dtype=object))
joblib.dump(ext, os.path.join(out, "models", "external_tcga_to_metabric.joblib"), compress=3)
_, m_idx = train_test_split(np.asarray(M_all.index, dtype=object), test_size=300,
                            stratify=yM.to_numpy(dtype=object), random_state=SEED)
save_expr(M_all.loc[m_idx, ext_genes], os.path.join(out, "data", "metabric_sample.npz"))
yM.loc[m_idx].rename("subtype").to_csv(os.path.join(out, "data", "metabric_sample_labels.csv"))

for d in ("data", "models"):
    for f in sorted(os.listdir(os.path.join(out, d))):
        print(f"{d}/{f}: {os.path.getsize(os.path.join(out, d, f)) / 1e6:.2f} MB")
