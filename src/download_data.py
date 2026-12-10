"""Download the raw cBioPortal files used in this project (about 1 GB in total).

Usage: python download_data.py <raw_dir>
Source: the cBioPortal datahub (https://github.com/cBioPortal/datahub), studies
brca_tcga_pan_can_atlas_2018 (TCGA-BRCA PanCancer Atlas) and brca_metabric (METABRIC).
Files are saved as <study>_<file name>, which is what load_data.py expects.
"""
import os
import sys
import urllib.request

BASE = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public"
FILES = [
    "brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt",
    "brca_tcga_pan_can_atlas_2018/data_clinical_patient.txt",
    "brca_tcga_pan_can_atlas_2018/data_clinical_sample.txt",
    "brca_metabric/data_mrna_illumina_microarray.txt",
    "brca_metabric/data_clinical_patient.txt",
    "brca_metabric/data_clinical_sample.txt",
]

if __name__ == "__main__":
    raw = sys.argv[1]
    os.makedirs(raw, exist_ok=True)
    for f in FILES:
        out = os.path.join(raw, f.replace("/", "_"))
        if os.path.exists(out):
            print("already have", out)
            continue
        print("downloading", f)
        urllib.request.urlretrieve(f"{BASE}/{f}", out)
        print(f"  {os.path.getsize(out) / 1e6:.0f} MB")
