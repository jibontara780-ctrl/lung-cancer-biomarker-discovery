# ============================================================
# FINAL INTERSECTION:
# ML COMMON GENES vs COMMON DEGs
# + VENN DIAGRAM
# ============================================================

import pandas as pd
import os
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Venn diagram package
# ------------------------------------------------------------
try:
    from matplotlib_venn import venn2
except ImportError:
    raise ImportError(
        "\nmatplotlib-venn is not installed.\n"
        "Please install it using:\n\n"
        "pip3 install matplotlib-venn\n"
    )


# ============================================================
# FILE PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INTERSECTION_DIR = os.path.join(
    PROJECT_ROOT, "results", "gene_intersection"
)
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

os.makedirs(INTERSECTION_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

ml_file = os.path.join(
    INTERSECTION_DIR,
    "Common_Genes_2000_Boruta_SVMRFE_LIME.csv"
)

deg_file = os.path.join(
    PROJECT_ROOT,
    "results",
    "deg_analysis",
    "Common_DEGs_4_Datasets.csv"
)
if not os.path.exists(deg_file):
    deg_file = os.path.join(
        DATA_DIR,
        "Common_DEGs_4_Datasets.csv"
    )

output_file = os.path.join(
    INTERSECTION_DIR,
    "Final_Common_Genes_ML_DEG.csv"
)

duplicate_output = os.path.join(
    INTERSECTION_DIR,
    "DEG_Duplicate_Genes.csv"
)


# ============================================================
# VENN OUTPUT FILES
# ============================================================

venn_png = os.path.join(
    FIGURES_DIR,
    "Venn_ML_Common_Genes_vs_Common_DEGs.png"
)

venn_pdf = os.path.join(
    FIGURES_DIR,
    "Venn_ML_Common_Genes_vs_Common_DEGs.pdf"
)


# ============================================================
# READ FILES
# ============================================================

ml_df = pd.read_csv(
    ml_file
)

deg_df = pd.read_csv(
    deg_file
)

print(
    "=" * 70
)

print(
    "FILE INFORMATION"
)

print(
    "=" * 70
)

print(
    "ML file shape :",
    ml_df.shape
)

print(
    "DEG file shape:",
    deg_df.shape
)

print(
    "\nML columns:"
)

print(
    ml_df.columns.tolist()
)

print(
    "\nDEG columns:"
)

print(
    deg_df.columns.tolist()
)


# ============================================================
# FIND GENE COLUMN
# ============================================================

def find_gene_column(
    df
):

    possible_columns = [
        "Gene",
        "gene",
        "GENE",
        "Gene_Name",
        "GeneName",
        "gene_name",
        "Gene Symbol",
        "Gene_Symbol",
        "gene_symbol",
        "GeneSymbol",
        "Symbol",
        "symbol",
        "Common_Gene",
        "common_gene",
        "Feature",
        "feature",
        "Feature_Name",
        "feature_name"
    ]

    # --------------------------------------------------------
    # Exact match
    # --------------------------------------------------------

    for col in possible_columns:

        if col in df.columns:

            return col

    # --------------------------------------------------------
    # Case-insensitive match
    # --------------------------------------------------------

    normalized = {
        str(col)
        .strip()
        .lower()
        .replace(" ", "_"): col
        for col in df.columns
    }

    for name in [
        "gene",
        "gene_name",
        "gene_symbol",
        "genesymbol",
        "symbol",
        "common_gene",
        "feature",
        "feature_name"
    ]:

        if name in normalized:

            return normalized[name]

    # --------------------------------------------------------
    # If only one column exists
    # --------------------------------------------------------

    if df.shape[1] == 1:

        return df.columns[0]

    raise ValueError(
        "Could not identify gene column.\n"
        f"Available columns: {df.columns.tolist()}"
    )


# ============================================================
# IDENTIFY GENE COLUMNS
# ============================================================

ml_gene_col = find_gene_column(
    ml_df
)

deg_gene_col = find_gene_column(
    deg_df
)

print(
    "\n" + "=" * 70
)

print(
    "GENE COLUMNS"
)

print(
    "=" * 70
)

print(
    "ML gene column :",
    ml_gene_col
)

print(
    "DEG gene column:",
    deg_gene_col
)


# ============================================================
# EXTRACT GENE LISTS
# ============================================================

ml_genes_raw = (
    ml_df[ml_gene_col]
    .dropna()
    .astype(str)
    .str.strip()
)

deg_genes_raw = (
    deg_df[deg_gene_col]
    .dropna()
    .astype(str)
    .str.strip()
)


# ============================================================
# REMOVE EMPTY VALUES ONLY
# ============================================================

ml_genes_raw = ml_genes_raw[
    ml_genes_raw != ""
]

deg_genes_raw = deg_genes_raw[
    deg_genes_raw != ""
]


# ============================================================
# RAW COUNTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "RAW GENE COUNTS"
)

print(
    "=" * 70
)

print(
    "ML raw gene entries :",
    len(ml_genes_raw)
)

print(
    "DEG raw gene entries:",
    len(deg_genes_raw)
)


# ============================================================
# CHECK DUPLICATE DEGs
# ============================================================

deg_duplicates = deg_genes_raw[
    deg_genes_raw.duplicated(
        keep=False
    )
]


if len(deg_duplicates) > 0:

    print(
        "\n" + "=" * 70
    )

    print(
        "DUPLICATE GENES FOUND IN DEG FILE"
    )

    print(
        "=" * 70
    )

    print(
        deg_duplicates
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Save duplicates
    # --------------------------------------------------------

    duplicate_df = pd.DataFrame(
        {
            "Duplicate_DEG":
                sorted(
                    deg_duplicates.unique()
                )
        }
    )

    duplicate_df.to_csv(
        duplicate_output,
        index=False
    )

    print(
        "\nDuplicate genes saved to:"
    )

    print(
        duplicate_output
    )

else:

    print(
        "\nNo duplicate genes found in DEG file."
    )


# ============================================================
# UNIQUE GENE SETS
# ============================================================

ml_set = set(
    ml_genes_raw
)

deg_set = set(
    deg_genes_raw
)


print(
    "\n" + "=" * 70
)

print(
    "UNIQUE GENE COUNTS"
)

print(
    "=" * 70
)

print(
    "ML unique genes :",
    len(ml_set)
)

print(
    "DEG unique genes:",
    len(deg_set)
)

print(
    "DEG duplicate entries:",
    len(deg_genes_raw) - len(deg_set)
)


# ============================================================
# FINAL INTERSECTION
# ============================================================

final_common_genes = sorted(
    ml_set.intersection(
        deg_set
    )
)


# ============================================================
# FINAL RESULT
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FINAL INTERSECTION"
)

print(
    "=" * 70
)

print(
    "ML unique genes       :",
    len(ml_set)
)

print(
    "DEG unique genes      :",
    len(deg_set)
)

print(
    "FINAL COMMON GENES    :",
    len(final_common_genes)
)


# ============================================================
# DISPLAY FINAL GENES
# ============================================================

print(
    "\nFinal common genes:"
)

for i, gene in enumerate(
    final_common_genes,
    start=1
):

    print(
        f"{i}. {gene}"
    )


# ============================================================
# SAVE FINAL COMMON GENES
# ============================================================

final_df = pd.DataFrame(
    {
        "Final_Common_Gene":
            final_common_genes
    }
)

final_df.to_csv(
    output_file,
    index=False
)


# ============================================================
# VENN DIAGRAM
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "CREATING VENN DIAGRAM"
)

print(
    "=" * 70
)


# ------------------------------------------------------------
# Create figure
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 8)
)


# ------------------------------------------------------------
# Two-set Venn
# ------------------------------------------------------------

venn = venn2(
    subsets=(
        ml_set,
        deg_set
    ),
    set_labels=(
        "ML Common Genes",
        "Common DEGs"
    ),
    ax=ax
)


# ============================================================
# BLACK CIRCLE BORDERS
# ============================================================

if venn is not None:

    for patch in venn.patches:

        if patch is not None:

            patch.set_edgecolor(
                "black"
            )

            patch.set_linewidth(
                2.2
            )


# ============================================================
# REGION LABELS
# ============================================================

if venn is not None:

    for region_id in [
        "10",
        "01",
        "11"
    ]:

        label = venn.get_label_by_id(
            region_id
        )

        if label is not None:

            label.set_fontsize(
                17
            )

            label.set_fontweight(
                "bold"
            )


# ============================================================
# SET LABELS
# ============================================================

if venn is not None:

    for label in venn.set_labels:

        if label is not None:

            label.set_fontsize(
                15
            )

            label.set_fontweight(
                "bold"
            )


# ============================================================
# TITLE
# ============================================================

ax.set_title(
    "Intersection of ML-Selected Genes and Common DEGs",
    fontsize=18,
    fontweight="bold",
    pad=22
)


# ============================================================
# FOOTNOTE
# ============================================================

fig.text(
    0.5,
    0.035,
    (
        f"ML Common Genes: {len(ml_set)} | "
        f"Common DEGs: {len(deg_set)} | "
        f"Final Common Genes: {len(final_common_genes)}"
    ),
    ha="center",
    fontsize=11
)


# ============================================================
# LAYOUT
# ============================================================

plt.tight_layout(
    rect=[
        0,
        0.07,
        1,
        0.95
    ]
)


# ============================================================
# SAVE PNG
# ============================================================

plt.savefig(
    venn_png,
    dpi=600,
    bbox_inches="tight"
)


# ============================================================
# SAVE PDF
# ============================================================

plt.savefig(
    venn_pdf,
    dpi=600,
    bbox_inches="tight"
)


# ============================================================
# SHOW FIGURE
# ============================================================

plt.show()


# ============================================================
# FINAL CONFIRMATION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "DONE"
)

print(
    "=" * 70
)

print(
    f"\nFinal common genes: "
    f"{len(final_common_genes)}"
)

print(
    "\nFinal common gene CSV:"
)

print(
    output_file
)

print(
    "\nVenn diagram PNG:"
)

print(
    venn_png
)

print(
    "\nVenn diagram PDF:"
)

print(
    venn_pdf
)

print(
    "\n" + "=" * 70
)