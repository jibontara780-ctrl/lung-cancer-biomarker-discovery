#!/usr/bin/env python3
"""
Download matched TCGA-LUAD, TCGA-LUSC (Primary Tumor -01 & Solid Tissue Normal -11),
and GTEx Normal Lung RNA-seq expression data for the 8 PPI-derived hub genes
from the UCSC Xena Toil hub (with automatic retries and fallback to tcga.xenahubs.net).
"""

from __future__ import annotations

import gzip
import io
import logging
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd
import requests
import xenaPython as xena

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "tcga_sensitivity"
LOGS_DIR = PROJECT_DIR / "logs" / "tcga_sensitivity"

GENES: List[str] = [
    "ACADL",
    "FABP4",
    "BTNL9",
    "COL10A1",
    "ADH1B",
    "CFD",
    "PLIN1",
    "PLIN2",
]

TOIL_HUB = "https://toil.xenahubs.net"
TOIL_EXPR_DATASET = "TcgaTargetGtex_rsem_gene_tpm"
TOIL_PHENO_DATASET = "TcgaTargetGTEX_phenotype.txt"
TOIL_PHENO_URL = "https://toil.xenahubs.net/download/TcgaTargetGTEX_phenotype.txt.gz"

TCGA_FALLBACK_HUB = "https://tcga.xenahubs.net"
TCGA_FALLBACK_DATASETS = {
    "TCGA-LUAD": "TCGA.LUAD.sampleMap/HiSeqV2",
    "TCGA-LUSC": "TCGA.LUSC.sampleMap/HiSeqV2",
}

T = TypeVar("T")


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure console and file logging."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("download_tcga_xena")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def with_retries(
    fn: Callable[[], T],
    description: str,
    logger: Optional[logging.Logger] = None,
    max_attempts: int = 4,
    base_delay: float = 2.0,
) -> T:
    """Execute a network operation with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                delay = base_delay * (2 ** (attempt - 1))
                if logger:
                    logger.warning(
                        "%s failed (attempt %d/%d: %s). Retrying in %.1fs...",
                        description,
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                time.sleep(delay)
    raise RuntimeError(f"{description} failed after {max_attempts} attempts: {last_exc}") from last_exc


def decode_xena_column(raw_values: List, code_str: str) -> List[str]:
    """Decode Xena categorical integer indices into string labels."""
    labels = code_str.split("\t")
    decoded: List[str] = []
    for val in raw_values:
        if val is None or val == "NaN" or (isinstance(val, float) and math.isnan(val)):
            decoded.append("")
        else:
            idx = int(val)
            decoded.append(labels[idx] if 0 <= idx < len(labels) else "")
    return decoded


def extract_patient_id(sample_id: str, study: str) -> str:
    """Extract 12-character TCGA patient barcode or GTEx donor prefix."""
    if study == "TCGA" or sample_id.startswith("TCGA-"):
        parts = sample_id.split("-")
        return "-".join(parts[:3]) if len(parts) >= 3 else sample_id[:12]
    if study == "GTEX" or sample_id.startswith("GTEX-"):
        parts = sample_id.split("-")
        return "-".join(parts[:2]) if len(parts) >= 2 else sample_id
    return sample_id


def fetch_toil_phenotype(logger: logging.Logger) -> pd.DataFrame:
    """Fetch Toil phenotype matrix via compressed HTTP download, falling back to chunked Xena API."""
    try:
        logger.info("Downloading Toil phenotype file: %s", TOIL_PHENO_URL)
        resp = with_retries(
            lambda: requests.get(TOIL_PHENO_URL, timeout=45),
            "Download Toil phenotype TSV.gz",
            logger=logger,
        )
        resp.raise_for_status()
        with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
            pheno_df = pd.read_csv(gz, sep="\t", dtype=str, encoding="latin-1")
        pheno_df = pheno_df.fillna("")
        logger.info("Downloaded phenotype matrix via HTTP: %d rows", len(pheno_df))
        return pheno_df
    except Exception as exc:
        logger.warning("Direct phenotype HTTP download failed (%s); using chunked xenaPython fetch.", exc)

    pheno_samples = with_retries(
        lambda: xena.dataset_samples(TOIL_HUB, TOIL_PHENO_DATASET, None),
        "Fetch Toil phenotype sample list",
        logger=logger,
    )
    pheno_fields = [
        "_study",
        "_primary_site",
        "_sample_type",
        "detailed_category",
        "primary disease or tissue",
    ]
    fc_entries = with_retries(
        lambda: xena.field_codes(TOIL_HUB, TOIL_PHENO_DATASET, pheno_fields),
        "Fetch Toil phenotype field codes",
        logger=logger,
    )
    code_map = {item["name"]: item["code"] for item in fc_entries}

    decoded_cols: Dict[str, List[str]] = {f: [] for f in pheno_fields}
    chunk_size = 4000
    for start in range(0, len(pheno_samples), chunk_size):
        batch = pheno_samples[start : start + chunk_size]
        raw_cols = with_retries(
            lambda b=batch: xena.dataset_fetch(TOIL_HUB, TOIL_PHENO_DATASET, b, pheno_fields),
            f"Fetch Toil phenotype chunk {start + 1}-{start + len(batch)}",
            logger=logger,
        )
        for field, col_vals in zip(pheno_fields, raw_cols):
            decoded_cols[field].extend(decode_xena_column(col_vals, code_map[field]))

    pheno_df = pd.DataFrame({"sample": pheno_samples})
    for field in pheno_fields:
        pheno_df[field] = decoded_cols[field]
    return pheno_df


def fetch_gene_expression_chunked(
    hub: str,
    dataset: str,
    samples: List[str],
    genes: List[str],
    chunk_size: int = 300,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Fetch gene-level expression values and verify Ensembl/probe mappings."""
    probe_info: Dict[str, List[str]] = {}
    probe_check = with_retries(
        lambda: xena.dataset_gene_probes_values(hub, dataset, samples[:2], genes),
        f"Check probe mapping on {dataset}",
        logger=logger,
    )
    if isinstance(probe_check, list) and len(probe_check) == 2:
        meta_dict = probe_check[0]
        if isinstance(meta_dict, dict) and "name" in meta_dict:
            probe_info["ensembl_or_probes"] = list(meta_dict["name"])

    gene_matrix: Dict[str, List[float]] = {g: [] for g in genes}
    total = len(samples)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        batch = samples[start:end]
        if logger:
            logger.info(
                "Fetching expression chunk %d-%d of %d from %s (%s)...",
                start + 1,
                end,
                total,
                hub,
                dataset,
            )
        res = with_retries(
            lambda b=batch: xena.dataset_gene_probe_avg(hub, dataset, b, genes),
            f"Fetch expression chunk {start + 1}-{end}",
            logger=logger,
        )
        returned_by_gene = {entry["gene"]: entry["scores"] for entry in res}

        for gene in genes:
            if gene not in returned_by_gene or not returned_by_gene[gene]:
                raise ValueError(f"Gene {gene} missing from {hub}/{dataset}")
            score_arrays = np.array(returned_by_gene[gene], dtype=float)
            vals = np.nanmean(score_arrays, axis=0) if score_arrays.ndim == 2 else score_arrays
            if len(vals) != len(batch):
                raise ValueError(
                    f"Length mismatch for {gene}: expected {len(batch)}, got {len(vals)}"
                )
            gene_matrix[gene].extend(vals.tolist())

    expr_df = pd.DataFrame(gene_matrix)
    expr_df.insert(0, "sample", samples)
    return expr_df, probe_info


def download_from_toil(logger: logging.Logger) -> pd.DataFrame:
    """Download matched TCGA-LUAD, TCGA-LUSC, and GTEx Normal Lung from UCSC Xena Toil hub."""
    logger.info("Connecting to UCSC Xena Toil hub: %s", TOIL_HUB)
    expr_meta = with_retries(
        lambda: xena.dataset_metadata(TOIL_HUB, TOIL_EXPR_DATASET),
        "Fetch Toil expression metadata",
        logger=logger,
    )
    logger.info("Expression dataset metadata: %s", expr_meta[0].get("name"))
    logger.info("Probemap attached: %s", expr_meta[0].get("probemap"))

    pheno_df = fetch_toil_phenotype(logger)
    expr_samples_set = set(
        with_retries(
            lambda: xena.dataset_samples(TOIL_HUB, TOIL_EXPR_DATASET, None),
            "Fetch Toil expression sample list",
            logger=logger,
        )
    )
    logger.info(
        "Total Toil phenotype samples: %d | expression samples: %d",
        len(pheno_df),
        len(expr_samples_set),
    )

    pheno_df = pheno_df[pheno_df["sample"].isin(expr_samples_set)].copy()

    # Strict Lung cohort definitions
    is_tcga = pheno_df["_study"] == "TCGA"
    is_luad = pheno_df["detailed_category"].str.contains("Lung Adenocarcinoma", na=False)
    is_lusc = pheno_df["detailed_category"].str.contains("Lung Squamous Cell Carcinoma", na=False)
    is_tumor = (pheno_df["_sample_type"] == "Primary Tumor") & pheno_df["sample"].str.endswith("-01")
    is_normal = (pheno_df["_sample_type"] == "Solid Tissue Normal") & pheno_df["sample"].str.endswith("-11")
    is_gtex_lung = (
        (pheno_df["_study"] == "GTEX")
        & (pheno_df["_primary_site"] == "Lung")
        & (pheno_df["_sample_type"] == "Normal Tissue")
    )

    conditions = [
        is_tcga & is_luad & is_tumor,
        is_tcga & is_luad & is_normal,
        is_tcga & is_lusc & is_tumor,
        is_tcga & is_lusc & is_normal,
        is_gtex_lung,
    ]
    group_labels = [
        "TCGA-LUAD Primary Tumor",
        "TCGA-LUAD Adjacent Normal",
        "TCGA-LUSC Primary Tumor",
        "TCGA-LUSC Adjacent Normal",
        "GTEx Normal Lung",
    ]

    pheno_df["group_label"] = np.select(conditions, group_labels, default="")
    filtered = pheno_df[pheno_df["group_label"] != ""].copy()

    meta_map = {
        "TCGA-LUAD Primary Tumor": ("TCGA-LUAD", "LUAD", "Primary Tumor", "Tumor"),
        "TCGA-LUAD Adjacent Normal": ("TCGA-LUAD", "LUAD", "Solid Tissue Normal", "Normal"),
        "TCGA-LUSC Primary Tumor": ("TCGA-LUSC", "LUSC", "Primary Tumor", "Tumor"),
        "TCGA-LUSC Adjacent Normal": ("TCGA-LUSC", "LUSC", "Solid Tissue Normal", "Normal"),
        "GTEx Normal Lung": ("GTEx-Lung", "Normal Lung", "GTEx Normal Lung", "Normal"),
    }
    mapped_cols = filtered["group_label"].map(meta_map)
    filtered["cohort"] = mapped_cols.apply(lambda x: x[0])
    filtered["histology"] = mapped_cols.apply(lambda x: x[1])
    filtered["tissue_class"] = mapped_cols.apply(lambda x: x[2])
    filtered["binary_status"] = mapped_cols.apply(lambda x: x[3])
    filtered["patient_id"] = [
        extract_patient_id(s, st) for s, st in zip(filtered["sample"], filtered["_study"])
    ]
    filtered = filtered.rename(columns={"primary disease or tissue": "primary_disease_or_tissue"})
    filtered["data_source"] = "UCSC_Xena_Toil_RSEM_TPM_log2p001"

    target_samples = filtered["sample"].tolist()
    logger.info("Filtered Lung cohort samples to download: %d", len(target_samples))

    expr_df, probe_info = fetch_gene_expression_chunked(
        TOIL_HUB, TOIL_EXPR_DATASET, target_samples, GENES, chunk_size=300, logger=logger
    )
    logger.info("Probe check info: %s", probe_info)

    merged = pd.merge(filtered, expr_df, on="sample", how="inner", validate="one_to_one")
    return merged


def download_from_tcga_fallback(logger: logging.Logger) -> pd.DataFrame:
    """Fallback downloader using tcga.xenahubs.net if Toil hub is unreachable."""
    logger.warning("Triggering fallback download from %s (no GTEx samples available).", TCGA_FALLBACK_HUB)
    frames: List[pd.DataFrame] = []
    for cohort_name, dataset_name in TCGA_FALLBACK_DATASETS.items():
        histology = cohort_name.split("-")[1]
        all_samples = with_retries(
            lambda ds=dataset_name: xena.dataset_samples(TCGA_FALLBACK_HUB, ds, None),
            f"Fetch sample list from {dataset_name}",
            logger=logger,
        )
        tumor_samples = [s for s in all_samples if s.endswith("-01")]
        normal_samples = [s for s in all_samples if s.endswith("-11")]
        keep_samples = tumor_samples + normal_samples

        expr_df, _ = fetch_gene_expression_chunked(
            TCGA_FALLBACK_HUB, dataset_name, keep_samples, GENES, chunk_size=300, logger=logger
        )
        meta_rows = []
        for s in keep_samples:
            is_tum = s.endswith("-01")
            meta_rows.append(
                {
                    "sample": s,
                    "_study": "TCGA",
                    "_primary_site": "Lung",
                    "_sample_type": "Primary Tumor" if is_tum else "Solid Tissue Normal",
                    "detailed_category": "Lung Adenocarcinoma" if histology == "LUAD" else "Lung Squamous Cell Carcinoma",
                    "primary_disease_or_tissue": "Lung Adenocarcinoma" if histology == "LUAD" else "Lung Squamous Cell Carcinoma",
                    "group_label": f"{cohort_name} {'Primary Tumor' if is_tum else 'Adjacent Normal'}",
                    "cohort": cohort_name,
                    "histology": histology,
                    "tissue_class": "Primary Tumor" if is_tum else "Solid Tissue Normal",
                    "binary_status": "Tumor" if is_tum else "Normal",
                    "patient_id": extract_patient_id(s, "TCGA"),
                    "data_source": "UCSC_Xena_TCGA_HiSeqV2_Fallback",
                }
            )
        meta_df = pd.DataFrame(meta_rows)
        frames.append(pd.merge(meta_df, expr_df, on="sample", how="inner", validate="one_to_one"))

    return pd.concat(frames, ignore_index=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(LOGS_DIR / "01_download_tcga_xena.log")

    try:
        df = download_from_toil(logger)
    except Exception as exc:
        logger.error("Toil hub download failed (%s); falling back to TCGA hub.", exc)
        df = download_from_tcga_fallback(logger)

    missing_genes = [g for g in GENES if g not in df.columns]
    if missing_genes:
        raise RuntimeError(f"Missing target genes: {missing_genes}")

    nan_counts = df[GENES].isna().sum()
    if nan_counts.sum() > 0:
        raise RuntimeError(f"Found NaN values in expression data:\n{nan_counts}")

    dup_samples = df["sample"].duplicated().sum()
    if dup_samples > 0:
        raise RuntimeError(f"Found {dup_samples} duplicate sample barcodes.")

    for (cohort, tissue), sub in df[df["_study"] == "TCGA"].groupby(["cohort", "tissue_class"]):
        dup_pts = sub["patient_id"].duplicated().sum()
        logger.info(
            "Check %s | %s: N=%d samples, unique patients=%d (duplicate patient barcodes=%d)",
            cohort,
            tissue,
            len(sub),
            sub["patient_id"].nunique(),
            dup_pts,
        )

    ordered_cols = [
        "sample",
        "patient_id",
        "cohort",
        "histology",
        "tissue_class",
        "group_label",
        "binary_status",
        "_study",
        "detailed_category",
        "primary_disease_or_tissue",
        "_primary_site",
        "_sample_type",
        "data_source",
    ] + GENES
    df = df[ordered_cols].sort_values(["group_label", "sample"]).reset_index(drop=True)

    out_path = DATA_DIR / "TCGA_GTEx_Lung_8HubGenes_Full.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    logger.info("Saved combined dataset (%d rows x %d cols) to %s", len(df), df.shape[1], out_path)

    print("\n=== Exact Sample Counts per Cohort / Histology / Tissue Class ===")
    summary = (
        df.groupby(["cohort", "histology", "tissue_class", "group_label"], sort=False)
        .agg(Samples=("sample", "count"), Unique_Patients=("patient_id", "nunique"))
        .reset_index()
    )
    print(summary.to_string(index=False))

    for hist_label, sub in [
        ("TCGA-LUAD", df[df["cohort"] == "TCGA-LUAD"]),
        ("TCGA-LUSC", df[df["cohort"] == "TCGA-LUSC"]),
        ("Combined TCGA Lung", df[df["_study"] == "TCGA"]),
    ]:
        tum_pts = set(sub.loc[sub["tissue_class"] == "Primary Tumor", "patient_id"])
        norm_pts = set(sub.loc[sub["tissue_class"] == "Solid Tissue Normal", "patient_id"])
        matched = tum_pts & norm_pts
        print(f"Matched patient pairs ({hist_label}): {len(matched)}")
        logger.info("Matched patient pairs (%s): %d", hist_label, len(matched))


if __name__ == "__main__":
    main()
