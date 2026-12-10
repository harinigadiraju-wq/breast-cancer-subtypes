"""Step 3: classification experiments.

Usage: python run_classification.py <processed_dir> <results_dir> <fig_dir> <model_dir>

1. Stratified 80/20 split of TCGA; 5-fold CV grid search on the 80% for every model.
2. Held-out test scores for the tuned models.
3. Sensitivity to the number of genes; ablation without the 50 PAM50 genes; PAM50 genes only.
4. External test: train on all of TCGA, test on METABRIC.
5. Genes picked by the L1 (lasso) model vs. the PAM50 list.
"""
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import plot_style as ps
from mlp import TorchMLP
from plot_style import plt
from preprocess import PAM50_GENES, SUBTYPES, GeneFilter, expressed_genes, load, zscore

warnings.filterwarnings("ignore", category=ConvergenceWarning)
proc, resdir, figdir, modeldir = sys.argv[1:5]
for d in (resdir, figdir, modeldir):
    os.makedirs(d, exist_ok=True)
ps.setup()
SEED = 0
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "balanced_acc": "balanced_accuracy", "accuracy": "accuracy"}

X_all, y_all = load(proc, "tcga")
idx_tr, idx_te = train_test_split(np.asarray(X_all.index, dtype=object), test_size=0.2,
                                  stratify=y_all.to_numpy(dtype=object), random_state=SEED)
genes = expressed_genes(X_all.loc[idx_tr])          # expression filter uses training tumors only
Xtr, Xte = X_all.loc[idx_tr, genes], X_all.loc[idx_te, genes]
ytr, yte = y_all.loc[idx_tr].to_numpy(dtype=object), y_all.loc[idx_te].to_numpy(dtype=object)
print(f"train {len(ytr)}, test {len(yte)}, candidate genes {len(genes)}")


def pipe(model, n_genes=2000):
    return Pipeline([("genes", GeneFilter(n_genes)), ("scale", StandardScaler()), ("model", model)])


MODELS = {
    "Majority class": (pipe(DummyClassifier(strategy="most_frequent")), {}),
    "Nearest centroid": (pipe(NearestCentroid()), {"genes__n_genes": [500, 2000, 5000]}),
    "k-nearest neighbors": (pipe(KNeighborsClassifier(weights="distance")),
                            {"genes__n_genes": [500, 2000], "model__n_neighbors": [5, 11, 21],
                             "model__metric": ["euclidean", "cosine"]}),
    "Logistic regression (L2)": (pipe(LogisticRegression(class_weight="balanced", max_iter=3000)),
                                 {"genes__n_genes": [500, 2000, 5000, 10000], "model__C": [0.01, 0.1, 1.0]}),
    "Logistic regression (L1)": (pipe(LogisticRegression(penalty="l1", solver="saga", class_weight="balanced", max_iter=3000)),
                                 {"model__C": [0.02, 0.05, 0.2]}),
    "Neural network (MLP)": (pipe(TorchMLP()), {"model__hidden": [(256,), (256, 64)], "model__dropout": [0.3, 0.5]}),
}

# ---------- 1-2. CV model selection + held-out test ----------
cv_rows, test_rows, best, preds = [], [], {}, {}
for name, (p, grid) in MODELS.items():
    t0 = time.time()
    gs = GridSearchCV(p, grid or {"genes__n_genes": [2000]}, scoring=SCORING, refit="macro_f1", cv=CV, n_jobs=2)
    gs.fit(Xtr.values, ytr)
    i = gs.best_index_
    r = gs.cv_results_
    cv_rows.append(dict(model=name, best_params=json.dumps({k.split("__")[1]: v for k, v in gs.best_params_.items()}),
                        cv_macro_f1=r["mean_test_macro_f1"][i], cv_macro_f1_sd=r["std_test_macro_f1"][i],
                        cv_balanced_acc=r["mean_test_balanced_acc"][i], cv_balanced_acc_sd=r["std_test_balanced_acc"][i],
                        cv_accuracy=r["mean_test_accuracy"][i], configs_tried=len(r["params"]),
                        seconds=time.time() - t0))
    best[name] = gs.best_estimator_
    pr = gs.predict(Xte.values)
    preds[name] = pr
    test_rows.append(dict(model=name, test_macro_f1=f1_score(yte, pr, average="macro"),
                          test_balanced_acc=balanced_accuracy_score(yte, pr), test_accuracy=accuracy_score(yte, pr),
                          **{f"F1_{s}": f for s, f in zip(SUBTYPES, f1_score(yte, pr, labels=SUBTYPES, average=None))}))
    print(f"{name:28s} CV F1 {cv_rows[-1]['cv_macro_f1']:.3f} ± {cv_rows[-1]['cv_macro_f1_sd']:.3f}  "
          f"test F1 {test_rows[-1]['test_macro_f1']:.3f}  {cv_rows[-1]['best_params']}  ({cv_rows[-1]['seconds']:.0f}s)")
cv_df, test_df = pd.DataFrame(cv_rows), pd.DataFrame(test_rows)
cv_df.to_csv(os.path.join(resdir, "classification_cv.csv"), index=False)
test_df.to_csv(os.path.join(resdir, "classification_test.csv"), index=False)
for name in ["Logistic regression (L2)", "Neural network (MLP)", "Nearest centroid"]:
    joblib.dump(best[name], os.path.join(modeldir, name.split(" (")[0].lower().replace(" ", "_") + ("_l2" if "L2" in name else "") + ".joblib"))
joblib.dump(list(genes), os.path.join(modeldir, "candidate_genes.joblib"))
best_name = test_df.loc[test_df.test_macro_f1.idxmax(), "model"]


def cv_scores(estimator, X, y):
    s = cross_validate(estimator, X, y, cv=CV, scoring=SCORING, n_jobs=2)
    return s["test_macro_f1"].mean(), s["test_macro_f1"].std(), s["test_balanced_acc"].mean()


# ---------- 3a. number of genes (L2 logistic regression, tuned C) ----------
lr = best["Logistic regression (L2)"]
ng_rows = []
for g in [50, 100, 500, 1000, 2000, 5000, len(genes)]:
    m = clone(lr).set_params(genes__n_genes=g)
    f, sd, ba = cv_scores(m, Xtr.values, ytr)
    ng_rows.append(dict(n_genes=g, cv_macro_f1=f, cv_macro_f1_sd=sd, cv_balanced_acc=ba))
ng = pd.DataFrame(ng_rows)
ng.to_csv(os.path.join(resdir, "classification_by_ngenes.csv"), index=False)
print(ng.round(3).to_string())

# ---------- 3b. ablation: without PAM50 genes, and PAM50 genes only ----------
pam_in = [g for g in PAM50_GENES if g in genes]
no_pam = [g for g in genes if g not in PAM50_GENES]
ab_rows = []
for name in ["Nearest centroid", "k-nearest neighbors", "Logistic regression (L2)", "Neural network (MLP)"]:
    for setting, cols, ng_override in [("All genes", list(genes), None), ("Without PAM50 genes", no_pam, None),
                                       ("PAM50 genes only", pam_in, len(pam_in))]:
        m = clone(best[name])
        if ng_override:
            m.set_params(genes__n_genes=ng_override)
        f, sd, ba = cv_scores(m, Xtr[cols].values, ytr)
        m.fit(Xtr[cols].values, ytr)
        ab_rows.append(dict(model=name, setting=setting, n_candidate_genes=len(cols), cv_macro_f1=f, cv_macro_f1_sd=sd,
                            test_macro_f1=f1_score(yte, m.predict(Xte[cols].values), average="macro")))
ab = pd.DataFrame(ab_rows)
ab.to_csv(os.path.join(resdir, "classification_ablation.csv"), index=False)
print(ab.round(3).to_string())

# ---------- 4. external test on METABRIC ----------
M_all, yM = load(proc, "metabric")
yM = yM.to_numpy(dtype=object)
shared = [g for g in genes if g in M_all.columns]
Xt_full, yt_full = X_all.loc[:, shared], y_all.to_numpy(dtype=object)
gf = GeneFilter(2000).fit(Xt_full.values)
shared_sel = [shared[i] for i in gf.idx_]
Zt = zscore(Xt_full[shared_sel].values)                 # TCGA standardized with TCGA statistics
Zm = zscore(M_all[shared_sel].values)                   # METABRIC standardized with its own statistics
tcga_mu, tcga_sd = Xt_full[shared_sel].values.mean(0), Xt_full[shared_sel].values.std(0) + 1e-8
Zm_naive = (M_all[shared_sel].values - tcga_mu) / tcga_sd  # what goes wrong without per-dataset scaling
ext_rows, ext_preds = [], {}
for name in ["Majority class", "Nearest centroid", "k-nearest neighbors", "Logistic regression (L2)",
             "Logistic regression (L1)", "Neural network (MLP)"]:
    model = clone(best[name].named_steps["model"])
    model.fit(Zt, yt_full)
    pr = model.predict(Zm)
    ext_preds[name] = pr
    pr_naive = model.predict(Zm_naive)
    ext_rows.append(dict(model=name, metabric_macro_f1=f1_score(yM, pr, average="macro"),
                         metabric_balanced_acc=balanced_accuracy_score(yM, pr), metabric_accuracy=accuracy_score(yM, pr),
                         metabric_macro_f1_tcga_scaling=f1_score(yM, pr_naive, average="macro"),
                         **{f"F1_{s}": f for s, f in zip(SUBTYPES, f1_score(yM, pr, labels=SUBTYPES, average=None))}))
ext = pd.DataFrame(ext_rows)
ext.to_csv(os.path.join(resdir, "classification_metabric.csv"), index=False)
print(ext.round(3).to_string())

# ---------- 5. lasso genes vs PAM50 ----------
l1 = best["Logistic regression (L1)"]
l1.fit(Xtr.values, ytr)
cand = [genes[i] for i in l1.named_steps["genes"].idx_]
coef = l1.named_steps["model"].coef_
picked = [g for g, c in zip(cand, np.abs(coef).max(0)) if c > 0]
pam_cand = [g for g in cand if g in PAM50_GENES]
overlap = sorted(set(picked) & set(PAM50_GENES))
p_val = hypergeom.sf(len(overlap) - 1, len(cand), len(pam_cand), len(picked))
lasso = dict(candidate_genes=len(cand), pam50_in_candidates=len(pam_cand), genes_picked=len(picked),
             pam50_picked=len(overlap), pam50_picked_list=overlap, hypergeom_p=float(p_val),
             expected_by_chance=len(picked) * len(pam_cand) / len(cand))
top = pd.DataFrame(coef.T, index=cand, columns=l1.named_steps["model"].classes_).loc[picked]
top["max_abs"] = top.abs().max(1)
top.sort_values("max_abs", ascending=False).to_csv(os.path.join(resdir, "lasso_genes.csv"))

summary = dict(n_train=len(ytr), n_test=len(yte), n_candidate_genes=len(genes), best_model_on_test=best_name,
               n_shared_genes_metabric=len(shared), pam50_genes_found=len(pam_in), lasso=lasso)
json.dump(summary, open(os.path.join(resdir, "classification_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))

# ---------- figures ----------
short = {"Majority class": "Majority class", "Nearest centroid": "Nearest centroid", "k-nearest neighbors": "kNN",
         "Logistic regression (L2)": "Logistic reg. (L2)", "Logistic regression (L1)": "Logistic reg. (L1)",
         "Neural network (MLP)": "Neural net (MLP)"}
m = cv_df.merge(test_df, on="model").merge(ext, on="model")
fig, ax = plt.subplots(figsize=(7.2, 2.8))
x = np.arange(len(m)); w = 0.26
for k, (col, lab, err) in enumerate([("cv_macro_f1", "TCGA 5-fold CV", "cv_macro_f1_sd"),
                                     ("test_macro_f1", "TCGA held-out test", None),
                                     ("metabric_macro_f1", "METABRIC (external)", None)]):
    ax.bar(x + (k - 1) * w, m[col], width=w - 0.03, color=ps.SERIES[k], label=lab,
           yerr=m[err] if err else None, error_kw=dict(lw=0.8, capsize=2, ecolor="#52606d"))
    for xi, v in zip(x, m[col]):
        ax.text(xi + (k - 1) * w, v + 0.03, f"{v:.2f}", ha="center", fontsize=6.3, color=ps.TEXT)
ax.set_xticks(x, [short[n] for n in m.model], fontsize=7.5)
ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ps.ygrid(ax)
plt.savefig(os.path.join(figdir, "fig_classifier_comparison.png")); plt.close()

cm = confusion_matrix(yte, preds[best_name], labels=SUBTYPES)
fig, ax = plt.subplots(figsize=(3.6, 3.0))
frac = cm / cm.sum(1, keepdims=True)
ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if frac[i, j] > 0.55 else ps.TEXT)
labs = [ps.SUBTYPE_NAMES[s].replace("-", "-\n") for s in SUBTYPES]
ax.set_xticks(range(5), labs, fontsize=6.8); ax.set_yticks(range(5), labs, fontsize=6.8)
ax.set_xlabel("Predicted"); ax.set_ylabel("True (PAM50)"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
ax.set_title(f"{short[best_name]}, TCGA test set", fontsize=9)
plt.savefig(os.path.join(figdir, "fig_confusion_test.png")); plt.close()

fig, ax = plt.subplots(figsize=(3.8, 2.6))
ax.errorbar(ng.n_genes, ng.cv_macro_f1, yerr=ng.cv_macro_f1_sd, fmt="-o", color=ps.SERIES[0], lw=2, ms=4.5, capsize=2, elinewidth=0.8)
ax.set_xscale("log"); ax.set_xlabel("Number of most-variable genes used"); ax.set_ylabel("CV macro F1")
ax.set_title("Logistic regression (L2)", fontsize=9); ps.ygrid(ax)
plt.savefig(os.path.join(figdir, "fig_ngenes.png")); plt.close()

fig, ax = plt.subplots(figsize=(5.2, 2.6))
settings = ["All genes", "Without PAM50 genes", "PAM50 genes only"]
models_ab = ab.model.unique()
x = np.arange(len(models_ab)); w = 0.26
for k, s in enumerate(settings):
    vals = ab[ab.setting == s].set_index("model").loc[models_ab, "cv_macro_f1"]
    ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=ps.SERIES[k], label=s)
    for xi, v in zip(x, vals):
        ax.text(xi + (k - 1) * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.3, color=ps.TEXT)
ax.set_xticks(x, [short[n] for n in models_ab], fontsize=7.5); ax.set_ylim(0, 1.05); ax.set_ylabel("CV macro F1")
ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ps.ygrid(ax)
plt.savefig(os.path.join(figdir, "fig_ablation.png")); plt.close()
