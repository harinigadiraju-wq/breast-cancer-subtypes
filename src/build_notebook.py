"""Write project.ipynb (cells only; run it afterwards with: jupyter nbconvert --to notebook --execute --inplace project.ipynb)."""
import sys

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Predicting Breast Cancer Subtypes from Gene Expression
**CS 184A/284A final project — Harini Gadiraju**

This notebook demonstrates the trained models on a small sample of the data:

1. The **197 held-out TCGA test tumors** (never used for training or tuning), with three trained classifiers: L2 logistic regression (the best model), nearest centroid, and the neural network.
2. Examples where the best model works well, where it fails, and where it is unsure.
3. My own **k-means** implementation, run on the same test tumors without labels.
4. The **TCGA → METABRIC** external test on a 300-tumor METABRIC sample, showing why each dataset must be standardized on its own.

The models were trained offline by `src/run_classification.py`; `src/export_for_notebook.py` saved the slimmed-down versions loaded here. The whole notebook runs in well under a minute."""))

cells.append(code("""import sys, time
t_start = time.time()
sys.path.insert(0, "src")                      # mlp.py (TorchMLP) and kmeans.py live here
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix, adjusted_rand_score
from kmeans import KMeans

SUBTYPES = ["LumA", "LumB", "Her2", "Basal", "Normal"]
NAMES = {"LumA": "Luminal A", "LumB": "Luminal B", "Her2": "HER2-enriched", "Basal": "Basal-like", "Normal": "Normal-like"}

def load_expr(path):
    \"\"\"Expression was saved as round(log2 value x 1000) in 16-bit integers to keep the file small.\"\"\"
    z = np.load(path)
    return pd.DataFrame(z["values"] / 1000.0, index=z["samples"], columns=z["genes"])

X = load_expr("data/tcga_test_sample.npz")
y = pd.read_csv("data/tcga_test_labels.csv", index_col=0)["subtype"].loc[X.index]
print(f"TCGA test sample: {X.shape[0]} tumors x {X.shape[1]} genes (log2 expression)")
print(y.map(NAMES).value_counts().to_string())"""))

cells.append(md("## 1. Predict the subtype of held-out tumors"))
cells.append(code("""models = {name: joblib.load(f"models/{key}.joblib") for name, key in
          [("Logistic regression (L2)", "logreg_l2"), ("Nearest centroid", "nearest_centroid"), ("Neural network (MLP)", "mlp")]}

def predict(m, X):
    Z = m["scaler"].transform(X[m["genes"]].values)
    return m["model"].predict(Z)

rows = []
for name, m in models.items():
    pred = predict(m, X)
    rows.append({"model": name, "genes used": len(m["genes"]),
                 "macro F1": f1_score(y, pred, average="macro"),
                 "balanced accuracy": balanced_accuracy_score(y, pred),
                 "accuracy": accuracy_score(y, pred)})
pd.DataFrame(rows).round(3)"""))

cells.append(md("These are the same held-out test scores reported in the final report (Table 4). Below is the confusion matrix of the best model:"))
cells.append(code("""best = models["Logistic regression (L2)"]
pred = predict(best, X)
cm = pd.DataFrame(confusion_matrix(y, pred, labels=SUBTYPES),
                  index=[f"true {NAMES[s]}" for s in SUBTYPES], columns=[NAMES[s] for s in SUBTYPES])
cm"""))

cells.append(md("## 2. Where the model works well, where it fails, and where it is unsure"))
cells.append(code("""proba = pd.DataFrame(best["model"].predict_proba(best["scaler"].transform(X[best["genes"]].values)),
                     index=X.index, columns=best["model"].classes_)[SUBTYPES]
res = pd.DataFrame({"true": y.map(NAMES), "predicted": pd.Series(pred, index=X.index).map(NAMES),
                    "P(predicted)": proba.max(axis=1), "P(true)": [proba.loc[i, y.loc[i]] for i in X.index]})

print("Most confident correct predictions (one per subtype):")
ok = res[res.true == res.predicted]
display(ok.sort_values("P(predicted)", ascending=False).groupby("true").head(1).round(3))

print(f"All {int((res.true != res.predicted).sum())} mistakes on the test set:")
display(res[res.true != res.predicted].sort_values("P(true)").round(3))"""))
cells.append(md("""Most mistakes are between **Luminal A and Luminal B**, which also overlap in the PCA plot and could not be separated by clustering: these two subtypes differ mainly in how fast the tumor cells divide, which varies continuously rather than in two clear groups.

The least certain predictions overall:"""))
cells.append(code("""display(res.sort_values("P(predicted)").head(6).round(3))
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.hist(res.loc[res.true == res.predicted, "P(predicted)"], bins=20, range=(0.2, 1), alpha=0.8, label="correct")
ax.hist(res.loc[res.true != res.predicted, "P(predicted)"], bins=20, range=(0.2, 1), alpha=0.8, label="wrong")
ax.set_xlabel("Model confidence (probability of predicted class)"); ax.set_ylabel("Tumors"); ax.legend()
plt.show()"""))
cells.append(code("""conf = res.groupby(res.true == res.predicted)["P(predicted)"]
print(f"Median confidence: correct {conf.median()[True]:.2f}, wrong {conf.median()[False]:.2f}")
print(f"Mistakes made with confidence above 0.8: {int((res.loc[res.true != res.predicted, 'P(predicted)'] > 0.8).sum())}")"""))
cells.append(md("Wrong predictions have lower confidence on average, but a good share of mistakes are made with high confidence, so a low probability is a warning sign while a high one is not a guarantee."))

cells.append(md("## 3. My own k-means, without labels"))
cells.append(code("""genes2000 = models["Nearest centroid"]["genes"]            # the 2,000 most variable genes
Z = X[genes2000].values
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(Z)
print(f"k-means within-cluster sum of squares: {km.inertia_:,.0f}")
print(f"Adjusted Rand index vs. PAM50 labels: {adjusted_rand_score(y, km.labels_):.3f}")
pd.crosstab(pd.Series(km.labels_ + 1, index=X.index, name="cluster"), y.map(NAMES).rename("PAM50"))[[NAMES[s] for s in SUBTYPES]]"""))
cells.append(md("Even on these 197 tumors, one cluster is almost entirely Basal-like, while Luminal A and B are spread over several clusters, the same pattern as on all 981 TCGA tumors in the report."))

cells.append(md("## 4. External test: TCGA-trained models on METABRIC"))
cells.append(code("""ext = joblib.load("models/external_tcga_to_metabric.joblib")
M = load_expr("data/metabric_sample.npz")[ext["genes"]]
yM = pd.read_csv("data/metabric_sample_labels.csv", index_col=0)["subtype"].loc[M.index]
print(f"METABRIC sample: {M.shape[0]} tumors (microarray), {M.shape[1]} genes shared with TCGA")

Z_own = (M.values - M.values.mean(0)) / (M.values.std(0) + 1e-8)      # standardize METABRIC on its own
Z_tcga = (M.values - ext["tcga_mean"]) / ext["tcga_sd"]               # wrongly reuse TCGA's mean and SD
rows = []
for key, name in [("nearest_centroid", "Nearest centroid"), ("logreg_l2", "Logistic regression (L2)")]:
    rows.append({"model": name,
                 "macro F1, METABRIC scaled on its own": f1_score(yM, ext[key].predict(Z_own), average="macro"),
                 "macro F1, METABRIC scaled with TCGA stats": f1_score(yM, ext[key].predict(Z_tcga), average="macro")})
pd.DataFrame(rows).round(3)"""))
cells.append(md("""RNA-seq and microarray values live on different scales, so a model trained on TCGA only transfers when each dataset is standardized separately. (On this 300-tumor sample the scores differ slightly from the full 1,756-tumor results in the report, because the standardization uses only these 300 tumors.)"""))
cells.append(code("""print(f"Notebook ran in {time.time() - t_start:.1f} seconds")"""))

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
