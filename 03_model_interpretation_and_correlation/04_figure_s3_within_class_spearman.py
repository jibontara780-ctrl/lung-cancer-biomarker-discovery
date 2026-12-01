import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

# ============================================================
# 1. FILE PATHS (PORTABLE REPO-RELATIVE PATHS)
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Post-ComBat / preprocessed expression matrix (448 rows × genes)
EXPR_PATH = os.path.join(PROJECT_ROOT, "data", "combined_combat_preprocessed.csv")

# Optional: path to 01_Sample_Fold_Assignments.csv if expression file lacks Analysis_Label
LABELS_PATH = None  # Example: os.path.join(PROJECT_ROOT, "results", "ml_pipeline", "01_Sample_Fold_Assignments.csv")

# Output directory
OUT_DIR = os.path.join(PROJECT_ROOT, "figures", "Figure_S3_Within_Class_Spearman")
os.makedirs(OUT_DIR, exist_ok=True)

# Final 13-gene signature (exact order matching Figure 11)
GENES_13 = [
    "ABCA8", "ACADL", "ADAMTS8", "ADH1B", "BTNL9",
    "CA4", "CFD", "CLDN18", "CLIC5", "COL10A1",
    "FABP4", "GOLM1", "HHIP"
]

# ============================================================
# 2. LOAD DATA & RECONCILED LABELS (218 Normal, 230 Cancer)
# ============================================================
df = pd.read_csv(EXPR_PATH)

if LABELS_PATH is not None:
    meta = pd.read_csv(LABELS_PATH)
    # Match by GEO_Accession / Sample ID if available, otherwise align by row index
    id_cols_expr = [c for c in df.columns if c.lower() in ["geo_accession", "sample_id", "sample", "unnamed: 0"]]
    id_cols_meta = [c for c in meta.columns if c.lower() in ["geo_accession", "sample_id", "sample"]]
    if id_cols_expr and id_cols_meta and set(df[id_cols_expr[0]]).intersection(set(meta[id_cols_meta[0]])):
        df = df.merge(meta[[id_cols_meta[0], "Analysis_Label"]], left_on=id_cols_expr[0], right_on=id_cols_meta[0], how="inner")
        label_col = "Analysis_Label"
    else:
        assert len(df) == len(meta), f"Row mismatch: expr={len(df)}, meta={len(meta)}"
        df["Analysis_Label"] = meta["Analysis_Label"].values
        label_col = "Analysis_Label"
else:
    # Auto-detect label column in expression CSV
    candidate_labels = ["Analysis_Label", "Label", "label", "Target", "target", "Class", "class", "y"]
    found = [c for c in candidate_labels if c in df.columns]
    if not found:
        raise ValueError(f"Label column not found! Available columns: {df.columns[:10].tolist()}")
    label_col = found[0]

# Standardize binary labels: 0 = Normal, 1 = Cancer
y_raw = df[label_col]
if y_raw.dtype == object:
    y = y_raw.astype(str).str.strip().str.lower().map(
        lambda v: 1 if any(k in v for k in ["1", "cancer", "tumor", "tumour", "disease"]) else 0
    )
else:
    y = y_raw.astype(int)

# Verify all 13 genes exist
missing_genes = [g for g in GENES_13 if g not in df.columns]
if missing_genes:
    raise ValueError(f"Missing genes in expression matrix: {missing_genes}")

X_13 = df[GENES_13].apply(pd.to_numeric, errors="coerce")
X_tumor = X_13[y == 1].reset_index(drop=True)
X_normal = X_13[y == 0].reset_index(drop=True)

print(f"Total samples: {len(X_13)} | Tumor (1): {len(X_tumor)} | Normal (0): {len(X_normal)}")

# ============================================================
# 3. COMPUTE SPEARMAN CORRELATION & BH-FDR P-VALUES
# ============================================================
def compute_spearman_stats(X_sub, group_name):
    n_genes = len(GENES_13)
    rho_mat = np.zeros((n_genes, n_genes))
    pval_mat = np.zeros((n_genes, n_genes))

    for i in range(n_genes):
        for j in range(n_genes):
            if i == j:
                rho_mat[i, j] = 1.0
                pval_mat[i, j] = 0.0
            else:
                r, p = spearmanr(X_sub.iloc[:, i], X_sub.iloc[:, j], nan_policy="omit")
                rho_mat[i, j] = r
                pval_mat[i, j] = p

    rho_df = pd.DataFrame(rho_mat, index=GENES_13, columns=GENES_13)
    pval_df = pd.DataFrame(pval_mat, index=GENES_13, columns=GENES_13)

    # Extract unique upper-triangle pairs (13 * 12 / 2 = 78 pairs)
    pairs = []
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            pairs.append({
                "Group": group_name,
                "Gene_1": GENES_13[i],
                "Gene_2": GENES_13[j],
                "Spearman_rho": rho_mat[i, j],
                "Abs_rho": abs(rho_mat[i, j]),
                "Nominal_P": pval_mat[i, j]
            })
    pairs_df = pd.DataFrame(pairs)
    _, fdr_vals, _, _ = multipletests(pairs_df["Nominal_P"], method="fdr_bh")
    pairs_df["BH_FDR"] = fdr_vals
    pairs_df["Significant_FDR_0.05"] = pairs_df["BH_FDR"] < 0.05

    return rho_df, pval_df, pairs_df

rho_tumor, pval_tumor, pairs_tumor = compute_spearman_stats(X_tumor, "Within-Tumor")
rho_normal, pval_normal, pairs_normal = compute_spearman_stats(X_normal, "Within-Normal")
rho_pooled, _, pairs_pooled = compute_spearman_stats(X_13, "Pooled")

# Save CSV tables
rho_tumor.to_csv(os.path.join(OUT_DIR, "Within_Tumor_Spearman_Matrix.csv"))
rho_normal.to_csv(os.path.join(OUT_DIR, "Within_Normal_Spearman_Matrix.csv"))
summary_pairs = pd.concat([pairs_tumor, pairs_normal, pairs_pooled], ignore_index=True)
summary_pairs.to_csv(os.path.join(OUT_DIR, "Within_Class_Spearman_Pairwise_Stats.csv"), index=False)

# Print manuscript-ready summary stats
for name, p_df in [("Pooled (N=448)", pairs_pooled),
                   (f"Within-Tumor (n={len(X_tumor)})", pairs_tumor),
                   (f"Within-Normal (n={len(X_normal)})", pairs_normal)]:
    n_sig = int(p_df["Significant_FDR_0.05"].sum())
    n_pos = int((p_df["Spearman_rho"] > 0).sum())
    n_neg = int((p_df["Spearman_rho"] < 0).sum())
    top_pos = p_df.sort_values("Spearman_rho", ascending=False).iloc[0]
    top_neg = p_df.sort_values("Spearman_rho", ascending=True).iloc[0]
    print(f"\n--- {name} ---")
    print(f"Total unique pairs: {len(p_df)} | BH-FDR < 0.05: {n_sig}/{len(p_df)} ({100*n_sig/len(p_df):.1f}%)")
    print(f"Median |rho|: {p_df['Abs_rho'].median():.3f} | Mean |rho|: {p_df['Abs_rho'].mean():.3f} | Range rho: [{p_df['Spearman_rho'].min():.3f}, {p_df['Spearman_rho'].max():.3f}]")
    print(f"Positive pairs: {n_pos}, Negative pairs: {n_neg}")
    print(f"Strongest positive: {top_pos['Gene_1']}–{top_pos['Gene_2']} (rho = {top_pos['Spearman_rho']:.3f}, FDR = {top_pos['BH_FDR']:.2e})")
    print(f"Strongest negative: {top_neg['Gene_1']}–{top_neg['Gene_2']} (rho = {top_neg['Spearman_rho']:.3f}, FDR = {top_neg['BH_FDR']:.2e})")

# ============================================================
# 4. PLOT PUBLICATION-READY 2-PANEL SUPPLEMENTARY FIGURE S3
# ============================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8
})

fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=600)
cbar_ax = fig.add_axes([0.92, 0.16, 0.018, 0.70])

panels = [
    (axes[0], rho_tumor, f"(A) Within-Tumor Spearman Correlation (n = {len(X_tumor)})", False),
    (axes[1], rho_normal, f"(B) Within-Normal Spearman Correlation (n = {len(X_normal)})", True),
]

for ax, mat, title, show_cbar in panels:
    sns.heatmap(
        mat,
        ax=ax,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        linecolor="#EAEAEA",
        cbar=show_cbar,
        cbar_ax=cbar_ax if show_cbar else None,
        cbar_kws={"label": "Spearman correlation (ρ)"} if show_cbar else None,
    )
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Core Genes", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Core Genes" if not show_cbar else "", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", rotation=90, labelsize=9.5)
    ax.tick_params(axis="y", rotation=0, labelsize=9.5)

cbar_ax.tick_params(labelsize=9.5)
cbar_ax.yaxis.label.set_size(10.5)
cbar_ax.yaxis.label.set_weight("bold")

plt.subplots_adjust(left=0.06, right=0.90, top=0.90, bottom=0.14, wspace=0.18)

png_path = os.path.join(OUT_DIR, "Supplementary_Figure_S3_Within_Class_Spearman.png")
pdf_path = os.path.join(OUT_DIR, "Supplementary_Figure_S3_Within_Class_Spearman.pdf")
plt.savefig(png_path, dpi=600, bbox_inches="tight")
plt.savefig(pdf_path, dpi=600, bbox_inches="tight")
plt.close()

print(f"\nSaved successfully:\n  - {png_path}\n  - {pdf_path}")