# ============================================================
# INTERSECTION OF 2000 GENES FROM BORUTA, SVM-RFE AND LIME
# + VENN DIAGRAM
# ============================================================

import pandas as pd
import os
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Try importing matplotlib-venn
# ------------------------------------------------------------
try:
    from matplotlib_venn import venn3
except ImportError:
    raise ImportError(
        "\nmatplotlib-venn is not installed.\n"
        "Please run:\n\n"
        "pip3 install matplotlib-venn\n"
    )


# ============================================================
# 1. FILE PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
SUBSETS_DIR = os.path.join(
    PROJECT_ROOT, "results", "ml_pipeline", "Final_Full_Subsets"
)
INTERSECTION_DIR = os.path.join(
    PROJECT_ROOT, "results", "gene_intersection"
)
FIGURES_DIR = os.path.join(
    PROJECT_ROOT, "figures"
)

os.makedirs(INTERSECTION_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

boruta_file = os.path.join(
    SUBSETS_DIR, "Boruta", "Boruta_2000_genes.csv"
)

svm_rfe_file = os.path.join(
    SUBSETS_DIR, "SVM_RFE", "SVM_RFE_2000_genes.csv"
)

lime_file = os.path.join(
    SUBSETS_DIR, "LIME", "LIME_2000_genes.csv"
)


# ============================================================
# 2. OUTPUT PATHS
# ============================================================

output_file = os.path.join(
    INTERSECTION_DIR,
    "Common_Genes_2000_Boruta_SVMRFE_LIME.csv"
)

venn_png = os.path.join(
    FIGURES_DIR,
    "Venn_Diagram_2000_Genes_Boruta_SVMRFE_LIME.png"
)

venn_pdf = os.path.join(
    FIGURES_DIR,
    "Venn_Diagram_2000_Genes_Boruta_SVMRFE_LIME.pdf"
)


# ============================================================
# 3. READ CSV FILES
# ============================================================

print("\n")
print("=" * 70)
print("LOADING 2000-GENE SUBSETS")
print("=" * 70)

boruta_df = pd.read_csv(
    boruta_file
)

svm_rfe_df = pd.read_csv(
    svm_rfe_file
)

lime_df = pd.read_csv(
    lime_file
)

print(
    "\nBoruta shape :",
    boruta_df.shape
)

print(
    "SVM-RFE shape:",
    svm_rfe_df.shape
)

print(
    "LIME shape   :",
    lime_df.shape
)


# ============================================================
# 4. FUNCTION TO EXTRACT GENES
# ============================================================

def extract_genes(
    df,
    method_name
):

    # --------------------------------------------------------
    # Possible gene-column names
    # --------------------------------------------------------

    possible_gene_columns = [
        "Gene",
        "Gene_Name",
        "GeneName",
        "gene",
        "gene_name",
        "Feature",
        "feature",
        "Feature_Name"
    ]

    # --------------------------------------------------------
    # Check for explicit gene column
    # --------------------------------------------------------

    for col in possible_gene_columns:

        if col in df.columns:

            genes = (
                df[col]
                .dropna()
                .astype(str)
                .str.strip()
            )

            # Remove empty strings
            genes = genes[
                genes != ""
            ]

            return set(
                genes
            )

    # --------------------------------------------------------
    # Otherwise genes are represented by column names
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # target and Batch are metadata columns, NOT genes.
    #
    # --------------------------------------------------------

    excluded_columns = {
        "target",
        "Batch"
    }

    genes = []

    for col in df.columns:

        col_clean = str(
            col
        ).strip()

        if col_clean in excluded_columns:
            continue

        genes.append(
            col_clean
        )

    return set(
        genes
    )


# ============================================================
# 5. EXTRACT GENES
# ============================================================

boruta_genes = extract_genes(
    boruta_df,
    "Boruta"
)

svm_rfe_genes = extract_genes(
    svm_rfe_df,
    "SVM-RFE"
)

lime_genes = extract_genes(
    lime_df,
    "LIME"
)


# ============================================================
# 6. PRINT GENE COUNTS
# ============================================================

print("\n")
print("=" * 70)
print("NUMBER OF GENES")
print("=" * 70)

print(
    "Boruta :",
    len(boruta_genes)
)

print(
    "SVM-RFE:",
    len(svm_rfe_genes)
)

print(
    "LIME   :",
    len(lime_genes)
)


# ============================================================
# 7. FIND INTERSECTIONS
# ============================================================

# ------------------------------------------------------------
# Pairwise intersections
# ------------------------------------------------------------

boruta_svm = (
    boruta_genes
    &
    svm_rfe_genes
)

boruta_lime = (
    boruta_genes
    &
    lime_genes
)

svm_lime = (
    svm_rfe_genes
    &
    lime_genes
)

# ------------------------------------------------------------
# Three-way intersection
# ------------------------------------------------------------

common_genes = (
    boruta_genes
    &
    svm_rfe_genes
    &
    lime_genes
)

common_genes = sorted(
    common_genes
)


# ============================================================
# 8. PRINT INTERSECTION RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("INTERSECTION RESULTS")
print("=" * 70)

print(
    "\nBoruta ∩ SVM-RFE:",
    len(boruta_svm)
)

print(
    "Boruta ∩ LIME:",
    len(boruta_lime)
)

print(
    "SVM-RFE ∩ LIME:",
    len(svm_lime)
)

print(
    "\nBoruta ∩ SVM-RFE ∩ LIME:",
    len(common_genes)
)


# ============================================================
# 9. PRINT COMMON GENES
# ============================================================

print("\n")
print("=" * 70)
print("COMMON GENES")
print("=" * 70)

for i, gene in enumerate(
    common_genes,
    start=1
):

    print(
        f"{i}. {gene}"
    )


# ============================================================
# 10. SAVE COMMON GENES
# ============================================================

common_df = pd.DataFrame(
    {
        "Common_Gene":
            common_genes
    }
)

common_df.to_csv(
    output_file,
    index=False
)

print("\n")
print("=" * 70)
print("COMMON GENE FILE SAVED")
print("=" * 70)

print(
    "\nOutput:",
    output_file
)

print(
    "Common genes:",
    len(common_genes)
)


# ============================================================
# 11. CREATE VENN DIAGRAM
# ============================================================

print("\n")
print("=" * 70)
print("CREATING VENN DIAGRAM")
print("=" * 70)


fig, ax = plt.subplots(
    figsize=(10, 8)
)


# ------------------------------------------------------------
# Three-set Venn diagram
# ------------------------------------------------------------

venn = venn3(
    subsets=(
        boruta_genes,
        svm_rfe_genes,
        lime_genes
    ),
    set_labels=(
        "Boruta",
        "SVM-RFE",
        "LIME"
    ),
    ax=ax
)


# ============================================================
# 12. BLACK CIRCLE BORDERS
# ============================================================

if venn is not None:

    for patch in venn.patches:

        if patch is not None:

            patch.set_edgecolor(
                "black"
            )

            patch.set_linewidth(
                2.0
            )


# ============================================================
# 13. VENN LABEL FORMATTING
# ============================================================

# ------------------------------------------------------------
# Region number labels
# ------------------------------------------------------------

if venn is not None:

    for region_id in [
        "100",
        "010",
        "001",
        "110",
        "101",
        "011",
        "111"
    ]:

        label = venn.get_label_by_id(
            region_id
        )

        if label is not None:

            label.set_fontsize(
                15
            )

            label.set_fontweight(
                "bold"
            )


# ------------------------------------------------------------
# Set labels
# ------------------------------------------------------------

if venn is not None:

    for label in venn.set_labels:

        if label is not None:

            label.set_fontsize(
                14
            )

            label.set_fontweight(
                "bold"
            )


# ============================================================
# 14. TITLE
# ============================================================

ax.set_title(
    "Intersection of 2000-Gene Feature Sets",
    fontsize=18,
    fontweight="bold",
    pad=20
)


# ============================================================
# 15. FOOTNOTE
# ============================================================

fig.text(
    0.5,
    0.035,
    (
        f"Boruta: {len(boruta_genes)} genes | "
        f"SVM-RFE: {len(svm_rfe_genes)} genes | "
        f"LIME: {len(lime_genes)} genes | "
        f"Common: {len(common_genes)} genes"
    ),
    ha="center",
    fontsize=11
)


# ============================================================
# 16. LAYOUT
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
# 17. SAVE PNG
# ============================================================

plt.savefig(
    venn_png,
    dpi=600,
    bbox_inches="tight"
)


# ============================================================
# 18. SAVE PDF
# ============================================================

plt.savefig(
    venn_pdf,
    dpi=600,
    bbox_inches="tight"
)


# ============================================================
# 19. SHOW FIGURE
# ============================================================

plt.show()


# ============================================================
# 20. FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("VENN DIAGRAM CREATED SUCCESSFULLY")
print("=" * 70)

print(
    "\nPNG:",
    venn_png
)

print(
    "\nPDF:",
    venn_pdf
)

print(
    "\nCommon genes CSV:",
    output_file
)

print(
    "\nThree-way common genes:",
    len(common_genes)
)

print(
    "\n" + "=" * 70
)