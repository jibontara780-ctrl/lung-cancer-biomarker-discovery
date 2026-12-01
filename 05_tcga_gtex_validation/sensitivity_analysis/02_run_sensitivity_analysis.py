#!/usr/bin/env python3
"""
Run TCGA-only and histology-stratified (LUAD, LUSC) sensitivity analyses,
reference TCGA-vs-GTEx comparison, and within-patient matched-pair Wilcoxon
sensitivity checks across all 8 PPI-derived hub genes.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, rankdata, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "tcga_sensitivity"
TABLES_DIR = PROJECT_DIR / "results" / "tcga_sensitivity"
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

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure file and stdout logging."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("sensitivity_analysis")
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


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney rank-based ROC-AUC (handles ties identically to sklearn)."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes must be non-empty.")
    ranks = rankdata(scores, method="average")
    auc = (np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def stratified_bootstrap_auc_ci(
    tumor_scores: np.ndarray,
    normal_scores: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float]:
    """Compute 95% stratified bootstrap CI for ROC-AUC with fixed biological orientation."""
    rng = np.random.default_rng(seed)
    n_tum = len(tumor_scores)
    n_norm = len(normal_scores)
    y_boot = np.concatenate([np.ones(n_tum, dtype=int), np.zeros(n_norm, dtype=int)])

    boot_aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        tum_draw = tumor_scores[rng.integers(0, n_tum, size=n_tum)]
        norm_draw = normal_scores[rng.integers(0, n_norm, size=n_norm)]
        boot_aucs[b] = fast_auc(y_boot, np.concatenate([tum_draw, norm_draw]))

    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
    return float(ci_low), float(ci_high)


def compute_sample_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact sample and matched-patient-pair counts across cohorts and tissue classes."""
    rows = []

    def count_pairs(sub: pd.DataFrame) -> int:
        tum_pts = set(sub.loc[sub["tissue_class"] == "Primary Tumor", "patient_id"])
        norm_pts = set(sub.loc[sub["tissue_class"] == "Solid Tissue Normal", "patient_id"])
        return len(tum_pts & norm_pts)

    luad = df[df["cohort"] == "TCGA-LUAD"]
    lusc = df[df["cohort"] == "TCGA-LUSC"]
    tcga_all = df[df["_study"] == "TCGA"]
    gtex = df[df["_study"] == "GTEX"]

    specs = [
        ("TCGA-LUAD", "TCGA", "Lung Adenocarcinoma (LUAD)", luad),
        ("TCGA-LUSC", "TCGA", "Lung Squamous Cell Carcinoma (LUSC)", lusc),
        ("Combined TCGA Lung", "TCGA", "Combined NSCLC (LUAD + LUSC)", tcga_all),
        ("GTEx Normal Lung", "GTEx", "Normal Lung Tissue", gtex),
        ("Total Combined Dataset", "TCGA + GTEx", "All Lung Cohorts", df),
    ]

    for cohort_label, source, histology, sub in specs:
        tum_n = int((sub["tissue_class"] == "Primary Tumor").sum())
        adj_norm_n = int((sub["tissue_class"] == "Solid Tissue Normal").sum())
        gtex_norm_n = int((sub["tissue_class"] == "GTEx Normal Lung").sum())
        total_n = int(len(sub))
        matched_pairs = count_pairs(sub) if "TCGA" in source else 0
        unique_patients = int(sub["patient_id"].nunique())
        rows.append(
            {
                "Cohort": cohort_label,
                "Data_Source": source,
                "Histology": histology,
                "Primary_Tumor_N": tum_n,
                "Solid_Tissue_Normal_N": adj_norm_n,
                "GTEx_Normal_Lung_N": gtex_norm_n,
                "Total_Samples": total_n,
                "Unique_Patients_or_Donors": unique_patients,
                "Matched_Patient_Pairs": matched_pairs,
            }
        )

    return pd.DataFrame(rows)


def run_group_comparison(
    df_tumor: pd.DataFrame,
    df_normal: pd.DataFrame,
    comp_key: str,
    comp_label: str,
) -> pd.DataFrame:
    """Run Mann-Whitney U, BH-FDR, tumor-oriented ROC-AUC with 95% bootstrap CI, and Youden metrics."""
    n_tum = len(df_tumor)
    n_norm = len(df_normal)
    y_true = np.concatenate([np.ones(n_tum, dtype=int), np.zeros(n_norm, dtype=int)])

    records = []
    for gene in GENES:
        tum_vals = df_tumor[gene].to_numpy(dtype=float)
        norm_vals = df_normal[gene].to_numpy(dtype=float)

        tum_med = float(np.median(tum_vals))
        norm_med = float(np.median(norm_vals))
        med_diff = tum_med - norm_med

        if med_diff >= 0:
            direction = "Upregulated in tumor"
            sign = 1.0
        else:
            direction = "Downregulated in tumor"
            sign = -1.0

        u_stat, p_val = mannwhitneyu(tum_vals, norm_vals, alternative="two-sided")

        tum_oriented = sign * tum_vals
        norm_oriented = sign * norm_vals
        all_oriented = np.concatenate([tum_oriented, norm_oriented])

        auc_val = float(roc_auc_score(y_true, all_oriented))
        ci_low, ci_high = stratified_bootstrap_auc_ci(
            tum_oriented, norm_oriented, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
        )

        fpr, tpr, thresholds = roc_curve(y_true, all_oriented)
        youden_scores = tpr - fpr
        # Avoid artificial threshold=inf endpoint if tie occurs at 0
        valid_mask = np.isfinite(thresholds)
        if np.any(valid_mask):
            valid_idx = np.where(valid_mask)[0]
            best_idx = valid_idx[int(np.argmax(youden_scores[valid_idx]))]
        else:
            best_idx = int(np.argmax(youden_scores))

        youden_sens = float(tpr[best_idx])
        youden_spec = float(1.0 - fpr[best_idx])
        youden_j = float(youden_scores[best_idx])

        records.append(
            {
                "Comparison_ID": comp_key,
                "Comparison": comp_label,
                "Gene": gene,
                "Tumor_N": n_tum,
                "Normal_N": n_norm,
                "Tumor_Median": tum_med,
                "Normal_Median": norm_med,
                "Median_Diff": med_diff,
                "Direction": direction,
                "MWU_U": float(u_stat),
                "MWU_P_Value": float(p_val),
                "ROC_AUC": auc_val,
                "AUC_CI_Lower": ci_low,
                "AUC_CI_Upper": ci_high,
                "AUC_95CI": f"{auc_val:.3f} ({ci_low:.3f}–{ci_high:.3f})",
                "Youden_Sensitivity": youden_sens,
                "Youden_Specificity": youden_spec,
                "Youden_J": youden_j,
            }
        )

    res_df = pd.DataFrame(records)
    res_df["BH_FDR"] = false_discovery_control(res_df["MWU_P_Value"].to_numpy(), method="bh")

    col_order = [
        "Comparison_ID",
        "Comparison",
        "Gene",
        "Tumor_N",
        "Normal_N",
        "Tumor_Median",
        "Normal_Median",
        "Median_Diff",
        "Direction",
        "MWU_U",
        "MWU_P_Value",
        "BH_FDR",
        "ROC_AUC",
        "AUC_CI_Lower",
        "AUC_CI_Upper",
        "AUC_95CI",
        "Youden_Sensitivity",
        "Youden_Specificity",
        "Youden_J",
    ]
    return res_df[col_order]


def run_matched_pair_wilcoxon(df_tcga: pd.DataFrame, stratum_key: str, stratum_label: str) -> pd.DataFrame:
    """Compute within-patient matched-pair Wilcoxon signed-rank tests."""
    tum_df = df_tcga[df_tcga["tissue_class"] == "Primary Tumor"].copy()
    norm_df = df_tcga[df_tcga["tissue_class"] == "Solid Tissue Normal"].copy()

    if tum_df["patient_id"].duplicated().any() or norm_df["patient_id"].duplicated().any():
        raise ValueError(f"Duplicate patient barcodes detected within {stratum_key} tumor or normal subset.")

    tum_idx = tum_df.set_index("patient_id")
    norm_idx = norm_df.set_index("patient_id")
    matched_pts = sorted(set(tum_idx.index) & set(norm_idx.index))
    n_pairs = len(matched_pts)
    if n_pairs == 0:
        raise RuntimeError(f"No matched patient pairs found for {stratum_key}.")

    records = []
    for gene in GENES:
        tum_vals = tum_idx.loc[matched_pts, gene].to_numpy(dtype=float)
        norm_vals = norm_idx.loc[matched_pts, gene].to_numpy(dtype=float)
        diffs = tum_vals - norm_vals
        med_diff = float(np.median(diffs))
        tum_med = float(np.median(tum_vals))
        norm_med = float(np.median(norm_vals))

        if med_diff >= 0:
            direction = "Upregulated in tumor"
            concordant_pct = 100.0 * float(np.mean(diffs > 0))
        else:
            direction = "Downregulated in tumor"
            concordant_pct = 100.0 * float(np.mean(diffs < 0))

        w_stat, p_val = wilcoxon(tum_vals, norm_vals, alternative="two-sided")
        records.append(
            {
                "Stratum_ID": stratum_key,
                "Stratum": stratum_label,
                "Gene": gene,
                "Matched_Pairs_N": n_pairs,
                "Tumor_Median": tum_med,
                "Normal_Median": norm_med,
                "Median_Paired_Diff": med_diff,
                "Direction": direction,
                "Pct_Concordant_Pairs": concordant_pct,
                "Wilcoxon_W": float(w_stat),
                "Wilcoxon_P_Value": float(p_val),
            }
        )

    res_df = pd.DataFrame(records)
    res_df["BH_FDR"] = false_discovery_control(res_df["Wilcoxon_P_Value"].to_numpy(), method="bh")
    col_order = [
        "Stratum_ID",
        "Stratum",
        "Gene",
        "Matched_Pairs_N",
        "Tumor_Median",
        "Normal_Median",
        "Median_Paired_Diff",
        "Direction",
        "Pct_Concordant_Pairs",
        "Wilcoxon_W",
        "Wilcoxon_P_Value",
        "BH_FDR",
    ]
    return res_df[col_order]


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(LOGS_DIR / "02_run_sensitivity_analysis.log")

    in_path = DATA_DIR / "TCGA_GTEx_Lung_8HubGenes_Full.tsv"
    df = pd.read_csv(in_path, sep="\t")
    logger.info("Loaded dataset: %d rows x %d cols from %s", len(df), df.shape[1], in_path)

    if df[GENES].isna().sum().sum() > 0:
        raise RuntimeError("NaN values found in input expression dataset.")

    # 1. Sample breakdown
    sample_counts_df = compute_sample_counts(df)
    sample_counts_path = TABLES_DIR / "01_Sample_Counts_by_Source_Histology.csv"
    sample_counts_df.to_csv(sample_counts_path, index=False)
    sample_counts_df.to_csv(DATA_DIR / "sample_counts_breakdown.csv", index=False)
    logger.info("Saved sample counts breakdown to %s", sample_counts_path)
    print("\n=== 1. Sample Breakdown ===")
    print(sample_counts_df.to_string(index=False))

    # 2. Four primary & reference comparisons
    tcga_tum = df[(df["_study"] == "TCGA") & (df["tissue_class"] == "Primary Tumor")]
    tcga_norm = df[(df["_study"] == "TCGA") & (df["tissue_class"] == "Solid Tissue Normal")]
    luad_tum = df[(df["cohort"] == "TCGA-LUAD") & (df["tissue_class"] == "Primary Tumor")]
    luad_norm = df[(df["cohort"] == "TCGA-LUAD") & (df["tissue_class"] == "Solid Tissue Normal")]
    lusc_tum = df[(df["cohort"] == "TCGA-LUSC") & (df["tissue_class"] == "Primary Tumor")]
    lusc_norm = df[(df["cohort"] == "TCGA-LUSC") & (df["tissue_class"] == "Solid Tissue Normal")]
    gtex_norm = df[(df["_study"] == "GTEX") & (df["tissue_class"] == "GTEx Normal Lung")]

    comparisons = [
        (
            "TCGA_Only_Combined",
            "TCGA Combined (Primary Tumor vs. Solid Tissue Normal)",
            tcga_tum,
            tcga_norm,
        ),
        (
            "TCGA_LUAD_Only",
            "TCGA-LUAD (Primary Tumor vs. Solid Tissue Normal)",
            luad_tum,
            luad_norm,
        ),
        (
            "TCGA_LUSC_Only",
            "TCGA-LUSC (Primary Tumor vs. Solid Tissue Normal)",
            lusc_tum,
            lusc_norm,
        ),
        (
            "TCGA_vs_GTEx_Reference",
            "Reference: TCGA Primary Tumor vs. GTEx Normal Lung",
            tcga_tum,
            gtex_norm,
        ),
    ]

    comp_frames = []
    for comp_key, comp_label, t_df, n_df in comparisons:
        logger.info("Running sensitivity comparison: %s (T=%d, N=%d)", comp_key, len(t_df), len(n_df))
        res = run_group_comparison(t_df, n_df, comp_key, comp_label)
        comp_frames.append(res)
        print(f"\n=== {comp_label} ===")
        print(
            res[
                ["Gene", "Tumor_N", "Normal_N", "Median_Diff", "Direction", "BH_FDR", "AUC_95CI", "Youden_Sensitivity", "Youden_Specificity"]
            ].to_string(index=False)
        )

    all_comp_df = pd.concat(comp_frames, ignore_index=True)
    all_comp_path = DATA_DIR / "sensitivity_all_comparisons.csv"
    all_comp_df.to_csv(all_comp_path, index=False)
    logger.info("Saved all group comparisons to %s", all_comp_path)

    # 3. Matched-pair Wilcoxon signed-rank sensitivity checks
    paired_frames = []
    for s_key, s_label, sub_df in [
        ("Combined_TCGA_Lung", "Combined TCGA Lung Matched Pairs", df[df["_study"] == "TCGA"]),
        ("TCGA_LUAD", "TCGA-LUAD Matched Pairs", df[df["cohort"] == "TCGA-LUAD"]),
        ("TCGA_LUSC", "TCGA-LUSC Matched Pairs", df[df["cohort"] == "TCGA-LUSC"]),
    ]:
        p_res = run_matched_pair_wilcoxon(sub_df, s_key, s_label)
        paired_frames.append(p_res)
        print(f"\n=== {s_label} (N={p_res['Matched_Pairs_N'].iloc[0]}) ===")
        print(
            p_res[
                ["Gene", "Matched_Pairs_N", "Median_Paired_Diff", "Direction", "Pct_Concordant_Pairs", "Wilcoxon_P_Value", "BH_FDR"]
            ].to_string(index=False)
        )

    all_paired_df = pd.concat(paired_frames, ignore_index=True)
    all_paired_path = DATA_DIR / "sensitivity_matched_pairs.csv"
    all_paired_df.to_csv(all_paired_path, index=False)
    logger.info("Saved matched-pair Wilcoxon results to %s", all_paired_path)


if __name__ == "__main__":
    main()
