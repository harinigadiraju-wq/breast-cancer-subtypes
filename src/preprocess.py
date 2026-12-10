"""Preprocessing shared by the clustering and classification experiments.

GeneFilter is a scikit-learn transformer, so inside a Pipeline it is fit on
training folds only (no information from test samples leaks into gene choice).
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# The 50 genes of the PAM50 classifier (Parker et al., 2009). ORC6 was formerly ORC6L.
PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]
# Older name used by the TCGA RNA-seq gene annotation.
GENE_ALIASES = {"ORC6": "ORC6L"}
PAM50_GENES = PAM50_GENES + [GENE_ALIASES[g] for g in PAM50_GENES if g in GENE_ALIASES]
SUBTYPES = ["LumA", "LumB", "Her2", "Basal", "Normal"]


def load(proc_dir, name):
    """Return (expression DataFrame, label Series) for 'tcga' or 'metabric'."""
    X = pd.read_parquet(os.path.join(proc_dir, f"{name}_expr.parquet"))
    X.index = pd.Index(np.asarray(X.index, dtype=object))      # plain NumPy strings, not Arrow
    X.columns = pd.Index(np.asarray(X.columns, dtype=object))
    y = pd.read_csv(os.path.join(proc_dir, f"{name}_labels.csv"), index_col=0)["subtype"]
    y = pd.Series(np.asarray(y.loc[X.index], dtype=object), index=X.index, name="subtype")
    return X, y


def expressed_genes(X, min_value=1.0, min_fraction=0.2):
    """Genes with log2 expression > min_value in at least min_fraction of tumors."""
    return X.columns[(X > min_value).mean() >= min_fraction]


class GeneFilter(BaseEstimator, TransformerMixin):
    """Keep the n_genes most variable columns (variance computed on the data passed to fit)."""

    def __init__(self, n_genes=2000):
        self.n_genes = n_genes

    def fit(self, X, y=None):
        X = np.asarray(X)
        k = min(self.n_genes, X.shape[1])
        self.idx_ = np.sort(np.argsort(X.var(axis=0))[::-1][:k])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.idx_]


def zscore(X):
    """Standardize each column of a matrix to mean 0, sd 1."""
    X = np.asarray(X, dtype=np.float64)
    return (X - X.mean(0)) / (X.std(0) + 1e-8)
