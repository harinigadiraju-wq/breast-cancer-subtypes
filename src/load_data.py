"""Load the cBioPortal TCGA-BRCA (PanCancer Atlas) and METABRIC files,
attach PAM50 subtype labels, and save compact matrices for the experiments.

Usage:
    python load_data.py <raw_dir> <out_dir>

Outputs (in out_dir):
    tcga_expr.parquet      tumors x genes, log2(RSEM + 1)
    tcga_labels.csv        sample_id, subtype
    metabric_expr.parquet  tumors x genes, log2 microarray intensity
    metabric_labels.csv    sample_id, subtype (claudin-low and unclassified removed)
"""
import os
import sys

import numpy as np
import pandas as pd

SUBTYPES = ["LumA", "LumB", "Her2", "Basal", "Normal"]


def read_cbio_table(path):
    """cBioPortal clinical files start with '#' metadata lines."""
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False)


def read_expression(path):
    """Read a cBioPortal expression matrix and return a samples x genes DataFrame."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    df = df.dropna(subset=["Hugo_Symbol"])
    df = df.drop(columns=["Entrez_Gene_Id"])
    df = df.set_index("Hugo_Symbol")
    df = df.apply(pd.to_numeric, errors="coerce")
    # A few gene symbols appear more than once: keep the row with the highest mean.
    df = df.loc[df.mean(axis=1).sort_values(ascending=False).index]
    df = df[~df.index.duplicated(keep="first")]
    return df.T.astype(np.float32)


def load_tcga(raw):
    expr = read_expression(os.path.join(raw, "brca_tcga_pan_can_atlas_2018_data_mrna_seq_v2_rsem.txt"))
    expr = np.log2(expr.clip(lower=0) + 1)
    patients = read_cbio_table(os.path.join(raw, "brca_tcga_pan_can_atlas_2018_data_clinical_patient.txt"))
    samples = read_cbio_table(os.path.join(raw, "brca_tcga_pan_can_atlas_2018_data_clinical_sample.txt"))
    lab = samples[["SAMPLE_ID", "PATIENT_ID"]].merge(patients[["PATIENT_ID", "SUBTYPE"]], on="PATIENT_ID")
    lab["subtype"] = lab["SUBTYPE"].str.replace("BRCA_", "", regex=False)
    lab = lab[lab["subtype"].isin(SUBTYPES)].set_index("SAMPLE_ID")
    common = expr.index.intersection(lab.index)
    return expr.loc[common], lab.loc[common, ["subtype"]], len(expr)


def load_metabric(raw):
    expr = read_expression(os.path.join(raw, "brca_metabric_data_mrna_illumina_microarray.txt"))
    patients = read_cbio_table(os.path.join(raw, "brca_metabric_data_clinical_patient.txt"))
    samples = read_cbio_table(os.path.join(raw, "brca_metabric_data_clinical_sample.txt"))
    lab = samples[["SAMPLE_ID", "PATIENT_ID"]].merge(
        patients[["PATIENT_ID", "CLAUDIN_SUBTYPE", "OS_MONTHS", "OS_STATUS"]], on="PATIENT_ID")
    raw_counts = lab.set_index("SAMPLE_ID").reindex(expr.index)["CLAUDIN_SUBTYPE"].value_counts(dropna=False)
    lab = lab.rename(columns={"CLAUDIN_SUBTYPE": "subtype"})
    lab = lab[lab["subtype"].isin(SUBTYPES)].set_index("SAMPLE_ID")
    common = expr.index.intersection(lab.index)
    return expr.loc[common], lab.loc[common, ["subtype", "OS_MONTHS", "OS_STATUS"]], len(expr), raw_counts


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    t_expr, t_lab, t_total = load_tcga(raw)
    print(f"TCGA: {t_total} tumors with RNA-seq, {len(t_expr)} with a PAM50 label, {t_expr.shape[1]} genes")
    print(t_lab["subtype"].value_counts().to_string())
    m_expr, m_lab, m_total, m_raw = load_metabric(raw)
    print(f"\nMETABRIC: {m_total} tumors with expression, {len(m_expr)} kept, {m_expr.shape[1]} genes")
    print("All METABRIC labels before filtering:\n" + m_raw.to_string())
    print(m_lab["subtype"].value_counts().to_string())
    # METABRIC has some missing values: drop genes missing in >10% of tumors, fill the rest with the gene mean.
    keep = m_expr.isna().mean() <= 0.10
    m_expr = m_expr.loc[:, keep]
    m_expr = m_expr.fillna(m_expr.mean())
    t_expr.columns = t_expr.columns.astype(str)
    m_expr.columns = m_expr.columns.astype(str)
    print(f"Genes shared by both datasets: {len(t_expr.columns.intersection(m_expr.columns))}")
    t_expr.to_parquet(os.path.join(out, "tcga_expr.parquet"))
    t_lab.to_csv(os.path.join(out, "tcga_labels.csv"))
    m_expr.to_parquet(os.path.join(out, "metabric_expr.parquet"))
    m_lab.to_csv(os.path.join(out, "metabric_labels.csv"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
