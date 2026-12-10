# Predicting Breast Cancer Subtypes from Gene Expression

**CS 184A/284A final project — Harini Gadiraju**

This project compares unsupervised clustering (class discovery) with supervised classification (class prediction) for five PAM50 breast cancer molecular subtypes: Luminal A, Luminal B, HER2-enriched, Basal-like and Normal-like.

## Data

- TCGA-BRCA: 981 labeled tumors measured by RNA-seq, used for development, cross-validation and held-out testing.
- METABRIC: 1,756 tumors measured by microarray, used for an external cohort evaluation.
- Both are obtained from the [cBioPortal datahub](https://github.com/cBioPortal/datahub), studies `brca_tcga_pan_can_atlas_2018` and `brca_metabric`.

## Main results

| Experiment | Result |
|---|---|
| K-means, K = 5 | ARI 0.3403; 166 of 171 Basal-like tumors grouped together |
| L2 logistic regression, 5-fold CV | Macro F1 0.8519 |
| L2 logistic regression, held-out TCGA test | Macro F1 0.9061; accuracy 92.39% |
| Removing PAM50 genes | Macro F1 changed by less than 0.01 |
| L1 selected genes | 10 of 247 selected genes overlap PAM50 (hypergeometric p ≈ 0.000041) |
| External METABRIC cohort | Macro F1 0.64–0.71 with per-cohort scaling |

## Methods

Clustering experiments use k-means implemented from scratch (checked against scikit-learn), hierarchical clustering, and Gaussian mixture models. Supervised models include a majority baseline, nearest centroid, k-nearest neighbors, L1 and L2 logistic regression, and a PyTorch neural network. The TCGA supervised evaluation uses a stratified 80/20 split and 5-fold cross-validation with macro F1 as the selection metric.

The initial expressed-gene filter was computed on the 80% TCGA training partition before cross-validation. Variance-based selection and standardization were fitted within cross-validation folds. Held-out TCGA test tumors were not used to fit these preprocessing steps.

METABRIC evaluation uses separate per-cohort standardization, meaning its statistics use the full external cohort. Results describe cohort-level cross-study generalization, **not** prospective prediction of one isolated patient.

## Reproduction

Once the complete project files have been uploaded to this repository:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute project.ipynb
```

The full experiment scripts require raw TCGA-BRCA and METABRIC data from cBioPortal. Data preprocessing, full model training, experiment results, saved models, and demonstration notebook are supplied in the prepared project archive.

## References

- The Cancer Genome Atlas Network. *Nature* 490, 61–70 (2012).
- Curtis et al. *Nature* 486, 346–352 (2012).
- Parker et al. *Journal of Clinical Oncology* 27, 1160–1167 (2009).
- Cerami et al. *Cancer Discovery* 2, 401–404 (2012).
