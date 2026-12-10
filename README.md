# Predicting Breast Cancer Subtypes from Gene Expression

CS 184A/284A final project, Harini Gadiraju.

Can machine learning find and predict the five molecular subtypes of breast cancer (PAM50: Luminal A, Luminal B, HER2-enriched, Basal-like, Normal-like) from gene expression data alone? This project compares clustering methods (including my own k-means) and six classifiers on 981 tumors from TCGA, and tests the classifiers on 1,756 tumors from a second, independent study (METABRIC).

![Pipeline](figures/fig_pipeline.png)

## Main results

| | Result |
|---|---|
| Clustering (k-means, K = 5) | 166 of 171 Basal-like tumors in one cluster, but Luminal A and B mixed; adjusted Rand index 0.34 vs. PAM50 |
| Best classifier (L2 logistic regression) | macro F1 0.852 ± 0.042 in 5-fold CV, 0.906 on 197 held-out tumors |
| Without the 50 PAM50 genes | macro F1 0.843: the subtype signal is spread across the transcriptome |
| Lasso genes vs. PAM50 | 10 of 247 genes kept are PAM50 genes (2.5 expected by chance, p = 4 × 10⁻⁵) |
| External test on METABRIC | macro F1 0.64–0.71 across models; standardizing each dataset separately is essential (0.30 → 0.67 for logistic regression) |

Full tables are in [`results/`](results) and figures in [`figures/`](figures).

## Quick start

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute project.ipynb   # or open it in Jupyter; runs in ~5 seconds
```

The notebook loads the trained models and a small data sample, predicts the subtypes of the held-out TCGA tumors, shows where the best model is right, wrong and unsure, runs my k-means, and repeats the METABRIC test on a 300-tumor sample. [`project.html`](project.html) shows it with all outputs.

## Reproducing everything

The raw data (about 1 GB) are not stored here; they are downloaded from the [cBioPortal datahub](https://github.com/cBioPortal/datahub) (studies `brca_tcga_pan_can_atlas_2018` and `brca_metabric`). From `src/`:

```bash
python download_data.py ../data/raw                          # ~1 GB download
python load_data.py ../data/raw ../data/processed            # clean, log-transform, attach PAM50 labels
python explore.py ../data/processed ../figures               # Figures 1-2
python run_clustering.py ../data/processed ../results ../figures
python run_classification.py ../data/processed ../results ../figures ../models_full   # ~20 min (L1 grid search)
python export_for_notebook.py ../data/processed ../models_full ..                     # data/ and models/ for the notebook
```

## Repository contents

| Path | What it is |
|---|---|
| `project.ipynb`, `project.html` | Demo notebook and its HTML export |
| `src/download_data.py`, `src/load_data.py` | Download the cBioPortal files; parse, log-transform, attach labels, handle missing values |
| `src/preprocess.py` | Shared helpers: data loading, expressed-gene filter, top-variance gene filter (fit on training data only), PAM50 gene list |
| `src/kmeans.py` | k-means written from scratch in NumPy (k-means++ initialization, restarts) |
| `src/mlp.py` | PyTorch MLP wrapped as a scikit-learn classifier |
| `src/run_clustering.py` | All clustering experiments and figures |
| `src/run_classification.py` | Cross-validation, held-out test, gene-count sweep, PAM50 ablation, METABRIC test, lasso genes |
| `src/explore.py`, `src/make_pipeline_figure.py`, `src/plot_style.py` | Data figures, pipeline diagram, shared plot style |
| `src/export_for_notebook.py`, `src/build_notebook.py` | Build the notebook's data sample and slimmed models; write the notebook |
| `data/` | 197 held-out TCGA test tumors (10,000 genes) and 300 METABRIC tumors (2,000 genes), log2 expression × 1000 as 16-bit integers, with PAM50 labels (4.6 MB) |
| `models/` | Trained models: L2 logistic regression, nearest centroid, neural network, and the TCGA→METABRIC models |
| `results/` | Every result table (CSV/JSON) |
| `figures/` | Every figure |

## Data sources and citations

- TCGA-BRCA: The Cancer Genome Atlas Network, *Nature* 490:61–70 (2012).
- METABRIC: Curtis et al., *Nature* 486:346–352 (2012).
- Accessed through cBioPortal: Cerami et al., *Cancer Discovery* 2:401–404 (2012).
- PAM50: Parker et al., *Journal of Clinical Oncology* 27:1160–1167 (2009).

Both datasets are publicly available from cBioPortal; please follow their terms of use.

## Evaluation notes

The expressed-gene filter is calculated on the TCGA training partition before cross-validation, while per-gene variance selection and standardization are fitted within each CV fold. The independent TCGA test partition is not used to fit these steps. METABRIC results use per-cohort standardization, including cohort-level METABRIC statistics; these values describe transfer between cohorts and should not be read as performance when predicting a single new patient without cohort context.
