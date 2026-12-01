# ============================================================
# FIGURE 11
# SPEARMAN CORRELATION ANALYSIS OF FINAL CORE GENES
#
# Final Core Genes =
# Common ML Genes ∩ Common DEGs
#
# Current data:
# ML common genes = 133
# Common DEGs     = 110
# Final core genes = 13
#
# Correlation:
# Spearman correlation across all samples
#
# Output:
# 13 × 13 Spearman correlation heatmap
#
# NO artificial gene selection
# NO artificial correlation values
# NO forced 35-gene assumption
# ============================================================


import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

EXPRESSION_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "combined_combat_preprocessed.csv"
)

ML_COMMON_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "gene_intersection",
    "Common_Genes_2000_Boruta_SVMRFE_LIME.csv"
)

DEG_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deg_analysis",
    "Common_DEGs_4_Datasets.csv"
)
if not os.path.isfile(DEG_FILE):
    DEG_FILE = os.path.join(
        PROJECT_ROOT,
        "data",
        "Common_DEGs_4_Datasets.csv"
    )

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "figures",
    "Figure_11_Spearman_Correlation"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# Output files
FIGURE_PNG = os.path.join(
    OUTPUT_DIR,
    "Figure_11_Spearman_Correlation_Heatmap.png"
)

FIGURE_PDF = os.path.join(
    OUTPUT_DIR,
    "Figure_11_Spearman_Correlation_Heatmap.pdf"
)

CORE_GENES_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_11_Core_Genes.csv"
)

CORRELATION_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_11_Spearman_Correlation_Matrix.csv"
)


# ============================================================
# 2. HEADER
# ============================================================

print("=" * 75)
print("FIGURE 11 — SPEARMAN CORRELATION ANALYSIS")
print("=" * 75)

print("\nExpression file:")
print(EXPRESSION_FILE)

print("\nML common-gene file:")
print(ML_COMMON_FILE)

print("\nCommon DEG file:")
print(DEG_FILE)

print("\nOutput directory:")
print(OUTPUT_DIR)


# ============================================================
# 3. FILE CHECK
# ============================================================

for file_path in [
    EXPRESSION_FILE,
    ML_COMMON_FILE,
    DEG_FILE
]:

    if not os.path.isfile(file_path):

        raise FileNotFoundError(
            f"\nFile not found:\n{file_path}"
        )


# ============================================================
# 4. LOAD EXPRESSION DATA
# ============================================================

print("\n" + "=" * 75)
print("STEP 1 — LOADING EXPRESSION DATA")
print("=" * 75)

expression_df = pd.read_csv(
    EXPRESSION_FILE
)

print(
    "\nOriginal expression shape:",
    expression_df.shape
)


# ============================================================
# 5. REMOVE TARGET / BATCH
# ============================================================

metadata_columns = [
    "target",
    "Target",
    "TARGET",
    "Batch",
    "batch",
    "BATCH"
]

expression_df = expression_df.drop(
    columns=[
        col
        for col in metadata_columns
        if col in expression_df.columns
    ],
    errors="ignore"
).copy()


# ============================================================
# 6. CLEAN EXPRESSION COLUMN NAMES
# ============================================================

expression_df.columns = (
    expression_df.columns
    .astype(str)
    .str.strip()
)

print(
    "Expression matrix after removing metadata:",
    expression_df.shape
)


# ============================================================
# 7. LOAD ML COMMON GENES
# ============================================================

print("\n" + "=" * 75)
print("STEP 2 — LOADING ML COMMON GENES")
print("=" * 75)

ml_df = pd.read_csv(
    ML_COMMON_FILE
)

print(
    "\nML file shape:",
    ml_df.shape
)

print(
    "ML file columns:",
    ml_df.columns.tolist()
)


# ============================================================
# 8. IDENTIFY ML GENE COLUMN
# ============================================================

gene_column_candidates = [
    "Common_Gene",
    "Common_Genes",
    "Gene",
    "gene",
    "GENE",
    "Gene_Name",
    "GeneName",
    "Final_Common_Gene"
]

ml_gene_column = None

for col in gene_column_candidates:

    if col in ml_df.columns:

        ml_gene_column = col
        break


if ml_gene_column is None:

    if ml_df.shape[1] == 1:

        ml_gene_column = ml_df.columns[0]

    else:

        raise ValueError(
            "\nCould not identify ML gene column.\n"
            f"Available columns: {ml_df.columns.tolist()}"
        )


print(
    "\nDetected ML gene column:",
    ml_gene_column
)


# ============================================================
# 9. EXTRACT ML GENES
# ============================================================

ml_genes = (
    ml_df[ml_gene_column]
    .dropna()
    .astype(str)
    .str.strip()
)

ml_genes = ml_genes[
    ml_genes != ""
]

# Remove duplicates while preserving order
ml_genes = list(
    dict.fromkeys(
        ml_genes.tolist()
    )
)

print(
    "Unique ML common genes:",
    len(ml_genes)
)


# ============================================================
# 10. LOAD COMMON DEGs
# ============================================================

print("\n" + "=" * 75)
print("STEP 3 — LOADING COMMON DEGs")
print("=" * 75)

deg_df = pd.read_csv(
    DEG_FILE
)

print(
    "\nDEG file shape:",
    deg_df.shape
)

print(
    "DEG file columns:",
    deg_df.columns.tolist()
)


# ============================================================
# 11. IDENTIFY DEG GENE COLUMN
# ============================================================

deg_gene_column = None

for col in gene_column_candidates:

    if col in deg_df.columns:

        deg_gene_column = col
        break


if deg_gene_column is None:

    if deg_df.shape[1] == 1:

        deg_gene_column = deg_df.columns[0]

    else:

        raise ValueError(
            "\nCould not identify DEG gene column.\n"
            f"Available columns: {deg_df.columns.tolist()}"
        )


print(
    "\nDetected DEG gene column:",
    deg_gene_column
)


# ============================================================
# 12. EXTRACT DEG GENES
# ============================================================

deg_genes = (
    deg_df[deg_gene_column]
    .dropna()
    .astype(str)
    .str.strip()
)

deg_genes = deg_genes[
    deg_genes != ""
]

deg_genes = list(
    dict.fromkeys(
        deg_genes.tolist()
    )
)

print(
    "Unique common DEGs:",
    len(deg_genes)
)


# ============================================================
# 13. FINAL ML ∩ DEG INTERSECTION
# ============================================================

print("\n" + "=" * 75)
print("STEP 4 — FINAL ML ∩ DEG INTERSECTION")
print("=" * 75)


deg_set = set(
    deg_genes
)


# Preserve ML common-gene ordering
core_genes = [
    gene
    for gene in ml_genes
    if gene in deg_set
]


# Remove duplicates
core_genes = list(
    dict.fromkeys(
        core_genes
    )
)


print(
    "\nML common genes:",
    len(ml_genes)
)

print(
    "Common DEGs:",
    len(deg_genes)
)

print(
    "Final core genes:",
    len(core_genes)
)


# ============================================================
# 14. PRINT FINAL CORE GENES
# ============================================================

print("\nFinal core genes:")

for i, gene in enumerate(
    core_genes,
    start=1
):

    print(
        f"{i:02d}. {gene}"
    )


# ============================================================
# 15. VALIDATION
# ============================================================

if len(core_genes) < 2:

    raise ValueError(
        "\nLess than 2 core genes were identified."
    )


# IMPORTANT:
# No requirement for 35 genes.
#
# Your actual intersection is 13 genes.
# Therefore the correlation matrix will be 13 × 13.


# ============================================================
# 16. SAVE CORE GENE LIST
# ============================================================

core_gene_df = pd.DataFrame({
    "Core_Gene": core_genes
})

core_gene_df.to_csv(
    CORE_GENES_FILE,
    index=False
)

print(
    "\nCore gene list saved:"
)

print(
    CORE_GENES_FILE
)


# ============================================================
# 17. STRICT GENE MATCHING
# ============================================================

print("\n" + "=" * 75)
print("STEP 5 — MATCHING CORE GENES TO EXPRESSION DATA")
print("=" * 75)


expression_columns = [
    str(col).strip()
    for col in expression_df.columns
]


matched_columns = []

missing_genes = []


for gene in core_genes:

    # --------------------------------------------------------
    # Exact match
    # --------------------------------------------------------

    if gene in expression_columns:

        matched_columns.append(
            gene
        )

        continue


    # --------------------------------------------------------
    # Only if exact match does not exist:
    # search pandas duplicate suffix
    #
    # Example:
    # ABCA8
    # ABCA8.1
    # ABCA8.2
    # --------------------------------------------------------

    duplicate_candidates = [
        col
        for col in expression_columns
        if col.startswith(
            gene + "."
        )
        and col[len(gene) + 1:].isdigit()
    ]


    if len(duplicate_candidates) > 0:

        # Choose the first duplicate-suffixed version
        matched_columns.append(
            duplicate_candidates[0]
        )

    else:

        missing_genes.append(
            gene
        )


# ============================================================
# 18. MISSING GENE VALIDATION
# ============================================================

if len(missing_genes) > 0:

    print(
        "\nMissing core genes:"
    )

    for gene in missing_genes:

        print(
            " -",
            gene
        )


    raise ValueError(
        "\nSome final core genes are not present "
        "in Common_Genes_Expression.csv."
    )


print(
    "\nSuccessfully matched:",
    len(matched_columns),
    "of",
    len(core_genes),
    "core genes"
)


# ============================================================
# 19. BUILD CORE EXPRESSION MATRIX
# ============================================================

core_expression = pd.DataFrame(
    index=expression_df.index
)


for original_gene, matched_column in zip(
    core_genes,
    matched_columns
):

    core_expression[
        original_gene
    ] = expression_df[
        matched_column
    ].values


print(
    "\nCore expression matrix shape:",
    core_expression.shape
)


# ============================================================
# 20. NUMERIC CONVERSION
# ============================================================

core_expression = core_expression.apply(
    pd.to_numeric,
    errors="coerce"
)


# ============================================================
# 21. CHECK MISSING VALUES
# ============================================================

missing_count = int(
    core_expression.isna().sum().sum()
)

print(
    "\nMissing expression values:",
    missing_count
)


# ============================================================
# 22. MEDIAN IMPUTATION
# ============================================================

if missing_count > 0:

    print(
        "\nApplying column-wise median imputation..."
    )

    core_expression = core_expression.fillna(
        core_expression.median()
    )


# Final missing check
remaining_missing = int(
    core_expression.isna().sum().sum()
)


if remaining_missing > 0:

    raise ValueError(
        "\nMissing values remain after imputation."
    )


print(
    "Missing values after imputation:",
    remaining_missing
)


# ============================================================
# 23. CHECK ZERO-VARIANCE GENES
# ============================================================

zero_variance_genes = [
    gene
    for gene in core_expression.columns
    if core_expression[gene].nunique() <= 1
]


if len(zero_variance_genes) > 0:

    raise ValueError(
        "\nZero-variance genes detected:\n"
        f"{zero_variance_genes}"
    )


# ============================================================
# 24. SPEARMAN CORRELATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 6 — CALCULATING SPEARMAN CORRELATION")
print("=" * 75)


# ------------------------------------------------------------
# IMPORTANT:
#
# Rows    = samples
# Columns = genes
#
# Therefore:
#
# gene A vs gene B
# → correlation across all 448 samples
#
# Pandas rank-transforms internally for Spearman correlation.
# ------------------------------------------------------------

correlation_df = core_expression.corr(
    method="spearman"
)


# ============================================================
# 25. ENSURE CORRECT ORDER
# ============================================================

correlation_df = correlation_df.loc[
    core_genes,
    core_genes
]


# ============================================================
# 26. NUMERICAL CLEANUP
# ============================================================

correlation_df = correlation_df.clip(
    lower=-1,
    upper=1
)


# Self-correlation = 1
np.fill_diagonal(
    correlation_df.values,
    1.0
)


# ============================================================
# 27. VALIDATE MATRIX
# ============================================================

expected_shape = (
    len(core_genes),
    len(core_genes)
)


if correlation_df.shape != expected_shape:

    raise ValueError(
        "\nUnexpected correlation matrix shape.\n"
        f"Expected: {expected_shape}\n"
        f"Got: {correlation_df.shape}"
    )


# ============================================================
# 28. SAVE CORRELATION MATRIX
# ============================================================

correlation_df.to_csv(
    CORRELATION_FILE
)


print(
    "\nCorrelation matrix saved:"
)

print(
    CORRELATION_FILE
)


# ============================================================
# 29. CORRELATION RANGE
# ============================================================

corr_values = correlation_df.values

off_diagonal_mask = ~np.eye(
    len(core_genes),
    dtype=bool
)

off_diagonal_values = (
    corr_values[
        off_diagonal_mask
    ]
)


print(
    "\nOff-diagonal correlation range:"
)

print(
    "Minimum:",
    round(
        float(
            np.min(
                off_diagonal_values
            )
        ),
        4
    )
)

print(
    "Maximum:",
    round(
        float(
            np.max(
                off_diagonal_values
            )
        ),
        4
    )
)


# ============================================================
# 30. PRINT CORRELATION MATRIX
# ============================================================

print("\n" + "=" * 75)
print("SPEARMAN CORRELATION MATRIX")
print("=" * 75)

print(
    correlation_df.round(3)
)


# ============================================================
# 31. FIGURE SETTINGS
# ============================================================

sns.set_theme(
    style="white"
)


# ============================================================
# 32. CREATE FIGURE
# ============================================================

n_genes = len(
    core_genes
)


# Suitable size for 13 genes
fig, ax = plt.subplots(
    figsize=(12, 11)
)


# ============================================================
# 33. HEATMAP
# ============================================================

heatmap = sns.heatmap(

    correlation_df,

    ax=ax,

    cmap="coolwarm",

    # Full Spearman scale
    vmin=-1,
    vmax=1,

    center=0,

    square=True,

    linewidths=0.6,

    linecolor="white",

    xticklabels=core_genes,

    yticklabels=core_genes,

    cbar_kws={
        "label": "Spearman correlation",
        "shrink": 0.82
    }
)


# ============================================================
# 34. AXIS LABELS
# ============================================================

ax.set_xlabel(
    "Core Genes",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Core Genes",
    fontsize=13,
    fontweight="bold",
    labelpad=12
)


# ============================================================
# 35. X-AXIS TICKS
# ============================================================

plt.setp(
    ax.get_xticklabels(),
    rotation=90,
    ha="center",
    va="top",
    fontsize=10
)


# ============================================================
# 36. Y-AXIS TICKS
# ============================================================

plt.setp(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=10
)


# ============================================================
# 37. COLORBAR
# ============================================================

cbar = heatmap.collections[
    0
].colorbar


cbar.ax.tick_params(
    labelsize=10
)


cbar.set_label(
    "Spearman correlation",
    fontsize=11
)



# ============================================================
# 39. LAYOUT
# ============================================================

plt.tight_layout()


# ============================================================
# 40. SAVE PNG
# ============================================================

plt.savefig(
    FIGURE_PNG,
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


# ============================================================
# 41. SAVE PDF
# ============================================================

plt.savefig(
    FIGURE_PDF,
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


# ============================================================
# 42. DISPLAY
# ============================================================

plt.show()


# ============================================================
# 43. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FIGURE 11 COMPLETED SUCCESSFULLY")
print("=" * 75)

print(
    "\nML common genes:",
    len(ml_genes)
)

print(
    "Common DEGs:",
    len(deg_genes)
)

print(
    "Final core genes:",
    len(core_genes)
)

print(
    "Expression samples:",
    core_expression.shape[0]
)

print(
    "Correlation matrix:",
    correlation_df.shape
)

print(
    "\nFigure PNG:"
)

print(
    FIGURE_PNG
)

print(
    "\nFigure PDF:"
)

print(
    FIGURE_PDF
)

print(
    "\nCore genes:"
)

print(
    CORE_GENES_FILE
)

print(
    "\nCorrelation matrix:"
)

print(
    CORRELATION_FILE
)

print("\n" + "=" * 75)
print("DONE")
print("=" * 75)