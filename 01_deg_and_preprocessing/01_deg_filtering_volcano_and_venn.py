import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# VENN DIAGRAM LIBRARY
# ============================================================

try:
    from venn import venn
except ImportError:
    raise ImportError(
        "\nThe 'venn' package is not installed.\n"
        "Please run:\n\n"
        "/usr/local/bin/python3 -m pip install venn\n"
    )


# ============================================================
# 1. FILE PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
folder = os.path.join(PROJECT_ROOT, "data", "deg_raw")

files = {
    "GSE18842": os.path.join(folder, "GSE18842_deg.txt"),
    "GSE19804": os.path.join(folder, "GSE19804_deg.txt"),
    "GSE151101": os.path.join(folder, "GSE151101_deg.txt"),
    "GSE31210": os.path.join(folder, "GSE31210_deg.txt")
}


# ============================================================
# 2. DEG THRESHOLDS
# ============================================================

ADJ_P_THRESHOLD = 0.05
LOGFC_THRESHOLD = 1.75


# ============================================================
# 3. OUTPUT FOLDERS
# ============================================================

output_folder = os.path.join(
    PROJECT_ROOT,
    "results",
    "deg_analysis"
)

figures_folder = os.path.join(
    PROJECT_ROOT,
    "figures",
    "deg_analysis"
)

os.makedirs(
    output_folder,
    exist_ok=True
)

os.makedirs(
    figures_folder,
    exist_ok=True
)


# ============================================================
# 4. POSSIBLE COLUMN NAMES
# ============================================================

GENE_COLUMNS = [
    "Gene.symbol",
    "Gene Symbol",
    "gene_symbol",
    "GeneSymbol",
    "Symbol",
    "symbol",
    "Gene",
    "gene",
    "gene_id",
    "Gene ID",
    "genes",
    "GeneName",
    "Gene.Name"
]


LOGFC_COLUMNS = [
    "logFC",
    "log2FC",
    "log2FoldChange",
    "log_fold_change",
    "LogFC",
    "LOGFC"
]


ADJP_COLUMNS = [
    "adj.P.Val",
    "adj.P.Val.",
    "adj_p_val",
    "adjusted_p_value",
    "Adjusted P-value",
    "adjusted_p",
    "FDR",
    "fdr",
    "padj",
    "P_adj",
    "p_adj",
    "adjP"
]


# ============================================================
# 5. COLUMN DETECTION FUNCTION
# ============================================================

def find_column(df, possible_columns):

    # --------------------------------------------------------
    # Exact match
    # --------------------------------------------------------

    for col in possible_columns:

        if col in df.columns:
            return col


    # --------------------------------------------------------
    # Case-insensitive match
    # --------------------------------------------------------

    lower_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }


    for col in possible_columns:

        key = col.strip().lower()

        if key in lower_map:
            return lower_map[key]


    return None


# ============================================================
# 6. STORE FILTERED GENE SETS
# ============================================================

filtered_gene_sets = {}

# Store statistics
dataset_statistics = {}


# ============================================================
# 7. PROCESS EACH DATASET
# ============================================================

for dataset, file_path in files.items():

    print("\n")
    print("=" * 75)
    print(dataset)
    print("=" * 75)

    print("Reading:")
    print(file_path)


    # --------------------------------------------------------
    # Check file exists
    # --------------------------------------------------------

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"\nFile not found:\n{file_path}"
        )


    # --------------------------------------------------------
    # Read TXT file
    # --------------------------------------------------------

    try:

        df = pd.read_csv(
            file_path,
            sep="\t"
        )

    except Exception as e:

        raise RuntimeError(
            f"\nCould not read {dataset}.\n"
            f"Error: {e}"
        )


    print("\nOriginal shape:")
    print(df.shape)


    print("\nColumns:")
    print(list(df.columns))


    # ========================================================
    # 8. DETECT REQUIRED COLUMNS
    # ========================================================

    gene_col = find_column(
        df,
        GENE_COLUMNS
    )


    logfc_col = find_column(
        df,
        LOGFC_COLUMNS
    )


    adjp_col = find_column(
        df,
        ADJP_COLUMNS
    )


    print("\nDetected columns:")

    print(
        "Gene       :",
        gene_col
    )

    print(
        "logFC      :",
        logfc_col
    )

    print(
        "Adjusted P :",
        adjp_col
    )


    # ========================================================
    # 9. CHECK COLUMNS
    # ========================================================

    if gene_col is None:

        raise ValueError(
            f"\n{dataset}: Gene column not found!\n"
            f"Available columns: {list(df.columns)}"
        )


    if logfc_col is None:

        raise ValueError(
            f"\n{dataset}: logFC column not found!\n"
            f"Available columns: {list(df.columns)}"
        )


    if adjp_col is None:

        raise ValueError(
            f"\n{dataset}: Adjusted P-value column not found!\n"
            f"Available columns: {list(df.columns)}"
        )


    # ========================================================
    # 10. CONVERT NUMERIC COLUMNS
    # ========================================================

    df[logfc_col] = pd.to_numeric(
        df[logfc_col],
        errors="coerce"
    )


    df[adjp_col] = pd.to_numeric(
        df[adjp_col],
        errors="coerce"
    )


    # ========================================================
    # 11. REMOVE INVALID ROWS
    # ========================================================

    df = df.dropna(
        subset=[
            gene_col,
            logfc_col,
            adjp_col
        ]
    )


    # ========================================================
    # 12. CLEAN GENE NAMES
    # ========================================================

    df[gene_col] = (
        df[gene_col]
        .astype(str)
        .str.strip()
    )


    # --------------------------------------------------------
    # Remove invalid gene names
    # --------------------------------------------------------

    df = df[
        (df[gene_col] != "") &
        (df[gene_col].str.lower() != "nan") &
        (df[gene_col].str.lower() != "na")
    ]


    # ========================================================
    # 13. DEG FILTER
    # ========================================================

    # Adjusted P-value < 0.05
    #
    # AND
    #
    # |logFC| >= 1.75

    filtered = df[
        (df[adjp_col] < ADJ_P_THRESHOLD) &
        (df[logfc_col].abs() >= LOGFC_THRESHOLD)
    ].copy()


    # ========================================================
    # 14. REMOVE DUPLICATE GENES
    # ========================================================

    filtered = filtered.drop_duplicates(
        subset=[gene_col]
    )


    # ========================================================
    # 15. UPREGULATED GENES
    # ========================================================

    upregulated = filtered[
        filtered[logfc_col] >= LOGFC_THRESHOLD
    ].copy()


    # ========================================================
    # 16. DOWNREGULATED GENES
    # ========================================================

    downregulated = filtered[
        filtered[logfc_col] <= -LOGFC_THRESHOLD
    ].copy()


    # ========================================================
    # 17. GET GENE SET
    # ========================================================

    genes = set(
        filtered[gene_col]
        .astype(str)
        .str.strip()
    )


    filtered_gene_sets[dataset] = genes


    # ========================================================
    # 18. STORE STATISTICS
    # ========================================================

    dataset_statistics[dataset] = {

        "Original_Genes":
            df[gene_col].nunique(),

        "Filtered_DEGs":
            len(genes),

        "Upregulated":
            len(upregulated),

        "Downregulated":
            len(downregulated)

    }


    # ========================================================
    # 19. SAVE FILTERED DEG TABLE
    # ========================================================

    filtered_table_file = os.path.join(
        output_folder,
        f"{dataset}_DEG_filtered.csv"
    )


    filtered.to_csv(
        filtered_table_file,
        index=False
    )


    # ========================================================
    # 20. SAVE GENE LIST
    # ========================================================

    gene_list_file = os.path.join(
        output_folder,
        f"{dataset}_DEG_genes.txt"
    )


    sorted_genes = sorted(
        genes
    )


    with open(
        gene_list_file,
        "w"
    ) as f:

        for gene in sorted_genes:

            f.write(
                gene + "\n"
            )


    # ========================================================
    # 21. SAVE UPREGULATED GENES
    # ========================================================

    up_file = os.path.join(
        output_folder,
        f"{dataset}_Upregulated_DEGs.csv"
    )


    upregulated.to_csv(
        up_file,
        index=False
    )


    # ========================================================
    # 22. SAVE DOWNREGULATED GENES
    # ========================================================

    down_file = os.path.join(
        output_folder,
        f"{dataset}_Downregulated_DEGs.csv"
    )


    downregulated.to_csv(
        down_file,
        index=False
    )


    # ========================================================
    # 23. PRINT RESULTS
    # ========================================================

    print("\n---------------------------------------")
    print("DEG FILTER RESULTS")
    print("---------------------------------------")

    print(
        "Original unique genes :",
        df[gene_col].nunique()
    )

    print(
        "Filtered DEGs         :",
        len(genes)
    )

    print(
        "Upregulated           :",
        len(upregulated)
    )

    print(
        "Downregulated         :",
        len(downregulated)
    )

    print("\nSaved:")

    print(filtered_table_file)
    print(gene_list_file)
    print(up_file)
    print(down_file)


    # ========================================================
    # 24. VOLCANO PLOT
    # ========================================================
    #
    # IMPORTANT:
    # The DEG filtering above remains exactly the same.
    #
    # Volcano plot uses the FULL valid dataset for background.
    #
    # Non-DEG       = LIGHT GRAY
    # Upregulated   = GREEN
    # Downregulated = ORANGE
    #
    # DEG definition:
    # Adjusted P-value < 0.05
    # AND |logFC| >= 1.75
    # ========================================================

    volcano_df = df.copy()


    # --------------------------------------------------------
    # Prevent log10(0)
    # --------------------------------------------------------

    volcano_df["adj_p_plot"] = (
        volcano_df[adjp_col]
        .clip(
            lower=np.nextafter(0, 1)
        )
    )


    # --------------------------------------------------------
    # -log10 adjusted P-value
    # --------------------------------------------------------

    volcano_df["neg_log10_adjP"] = (
        -np.log10(
            volcano_df["adj_p_plot"]
        )
    )


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    volcano_df["Status"] = "Not DEG"


    # Upregulated
    volcano_df.loc[
        (
            (volcano_df[adjp_col] < ADJ_P_THRESHOLD)
            &
            (volcano_df[logfc_col] >= LOGFC_THRESHOLD)
        ),
        "Status"
    ] = "Upregulated"


    # Downregulated
    volcano_df.loc[
        (
            (volcano_df[adjp_col] < ADJ_P_THRESHOLD)
            &
            (volcano_df[logfc_col] <= -LOGFC_THRESHOLD)
        ),
        "Status"
    ] = "Downregulated"


    # ========================================================
    # 25. CREATE VOLCANO FIGURE
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(10, 8),
        dpi=300
    )


    # --------------------------------------------------------
    # Background / Not DEG
    # LIGHT GRAY
    # --------------------------------------------------------

    background = volcano_df[
        volcano_df["Status"] == "Not DEG"
    ]


    ax.scatter(
        background[logfc_col],
        background["neg_log10_adjP"],
        s=10,
        alpha=0.45,
        c="lightgray",
        edgecolors="none",
        label="Not DEG",
        rasterized=True
    )


    # --------------------------------------------------------
    # Downregulated
    # ORANGE
    # --------------------------------------------------------

    down_plot = volcano_df[
        volcano_df["Status"] == "Downregulated"
    ]


    ax.scatter(
        down_plot[logfc_col],
        down_plot["neg_log10_adjP"],
        s=20,
        alpha=0.85,
        c="tab:orange",
        edgecolors="none",
        label=f"Downregulated ({len(downregulated)})",
        rasterized=True
    )


    # --------------------------------------------------------
    # Upregulated
    # GREEN
    # --------------------------------------------------------

    up_plot = volcano_df[
        volcano_df["Status"] == "Upregulated"
    ]


    ax.scatter(
        up_plot[logfc_col],
        up_plot["neg_log10_adjP"],
        s=20,
        alpha=0.85,
        c="tab:green",
        edgecolors="none",
        label=f"Upregulated ({len(upregulated)})",
        rasterized=True
    )


    # ========================================================
    # 26. VOLCANO THRESHOLD LINES
    # ========================================================

    # logFC = -1.75

    ax.axvline(
        -LOGFC_THRESHOLD,
        linestyle="--",
        linewidth=1.2,
        color="black",
        alpha=0.65
    )


    # logFC = +1.75

    ax.axvline(
        LOGFC_THRESHOLD,
        linestyle="--",
        linewidth=1.2,
        color="black",
        alpha=0.65
    )


    # Adjusted P-value = 0.05

    ax.axhline(
        -np.log10(ADJ_P_THRESHOLD),
        linestyle="--",
        linewidth=1.2,
        color="black",
        alpha=0.65
    )


    # ========================================================
    # 27. VOLCANO LABELS
    # ========================================================

    ax.set_xlabel(
        "log2 Fold Change",
        fontsize=13
    )


    ax.set_ylabel(
        "-log10 Adjusted P-value",
        fontsize=13
    )


    ax.set_title(
        f"{dataset} Volcano Plot",
        fontsize=16,
        fontweight="bold"
    )


    ax.legend(
        frameon=True,
        fontsize=10
    )


    ax.grid(False)


    plt.tight_layout()


    # ========================================================
    # 28. SAVE VOLCANO PNG
    # ========================================================

    volcano_png_file = os.path.join(
        figures_folder,
        f"{dataset}_Volcano_Plot.png"
    )


    plt.savefig(
        volcano_png_file,
        dpi=300,
        bbox_inches="tight"
    )


    # ========================================================
    # 29. SAVE VOLCANO PDF
    # ========================================================

    volcano_pdf_file = os.path.join(
        figures_folder,
        f"{dataset}_Volcano_Plot.pdf"
    )


    plt.savefig(
        volcano_pdf_file,
        bbox_inches="tight"
    )


    # ========================================================
    # 30. SHOW VOLCANO
    # ========================================================

    plt.show()

    plt.close()


    print("\nVolcano plot saved:")
    print(volcano_png_file)
    print(volcano_pdf_file)


# ============================================================
# 31. GET FOUR DATASET GENE SETS
# ============================================================

print("\n\n")

print("=" * 75)
print("COMMON DEG ANALYSIS - 4 DATASETS")
print("=" * 75)


genes_18842 = filtered_gene_sets[
    "GSE18842"
]


genes_19804 = filtered_gene_sets[
    "GSE19804"
]


genes_151101 = filtered_gene_sets[
    "GSE151101"
]


genes_31210 = filtered_gene_sets[
    "GSE31210"
]


# ============================================================
# 32. PAIRWISE INTERSECTIONS
# ============================================================

common_18842_19804 = (
    genes_18842 &
    genes_19804
)


common_18842_151101 = (
    genes_18842 &
    genes_151101
)


common_18842_31210 = (
    genes_18842 &
    genes_31210
)


common_19804_151101 = (
    genes_19804 &
    genes_151101
)


common_19804_31210 = (
    genes_19804 &
    genes_31210
)


common_151101_31210 = (
    genes_151101 &
    genes_31210
)


# ============================================================
# 33. THREE-WAY INTERSECTIONS
# ============================================================

common_18842_19804_151101 = (
    genes_18842 &
    genes_19804 &
    genes_151101
)


common_18842_19804_31210 = (
    genes_18842 &
    genes_19804 &
    genes_31210
)


common_18842_151101_31210 = (
    genes_18842 &
    genes_151101 &
    genes_31210
)


common_19804_151101_31210 = (
    genes_19804 &
    genes_151101 &
    genes_31210
)


# ============================================================
# 34. COMMON IN ALL FOUR
# ============================================================

common_all_four = (
    genes_18842 &
    genes_19804 &
    genes_151101 &
    genes_31210
)


# ============================================================
# 35. PRINT DEG COUNTS
# ============================================================

print("\nFiltered DEG counts:")

print(
    "GSE18842  :",
    len(genes_18842)
)


print(
    "GSE19804  :",
    len(genes_19804)
)


print(
    "GSE151101 :",
    len(genes_151101)
)


print(
    "GSE31210  :",
    len(genes_31210)
)


# ============================================================
# 36. PRINT PAIRWISE COUNTS
# ============================================================

print("\nPairwise common genes:")

print(
    "GSE18842 ∩ GSE19804  :",
    len(common_18842_19804)
)


print(
    "GSE18842 ∩ GSE151101 :",
    len(common_18842_151101)
)


print(
    "GSE18842 ∩ GSE31210  :",
    len(common_18842_31210)
)


print(
    "GSE19804 ∩ GSE151101 :",
    len(common_19804_151101)
)


print(
    "GSE19804 ∩ GSE31210  :",
    len(common_19804_31210)
)


print(
    "GSE151101 ∩ GSE31210 :",
    len(common_151101_31210)
)


# ============================================================
# 37. PRINT THREE-WAY COUNTS
# ============================================================

print("\nThree-way common genes:")

print(
    "GSE18842 ∩ GSE19804 ∩ GSE151101 :",
    len(common_18842_19804_151101)
)


print(
    "GSE18842 ∩ GSE19804 ∩ GSE31210 :",
    len(common_18842_19804_31210)
)


print(
    "GSE18842 ∩ GSE151101 ∩ GSE31210 :",
    len(common_18842_151101_31210)
)


print(
    "GSE19804 ∩ GSE151101 ∩ GSE31210 :",
    len(common_19804_151101_31210)
)


# ============================================================
# 38. PRINT ALL-FOUR COMMON GENES
# ============================================================

common_all_four = sorted(
    common_all_four
)


print("\n")
print("-" * 60)

print(
    "COMMON IN ALL FOUR :",
    len(common_all_four)
)

print("-" * 60)


print("\nCommon genes:")

for gene in common_all_four:

    print(gene)


# ============================================================
# 39. SAVE ALL-FOUR COMMON GENES - CSV
# ============================================================

common_csv_file = os.path.join(
    output_folder,
    "Common_DEGs_4_Datasets.csv"
)


pd.DataFrame({

    "Gene": common_all_four

}).to_csv(

    common_csv_file,

    index=False
)


# ============================================================
# 40. SAVE ALL-FOUR COMMON GENES - TXT
# ============================================================

common_txt_file = os.path.join(
    output_folder,
    "Common_DEGs_4_Datasets.txt"
)


with open(
    common_txt_file,
    "w"
) as f:

    for gene in common_all_four:

        f.write(
            gene + "\n"
        )


# ============================================================
# 41. SAVE PAIRWISE INTERSECTIONS
# ============================================================

pairwise_intersections = {

    "GSE18842_GSE19804":
        common_18842_19804,

    "GSE18842_GSE151101":
        common_18842_151101,

    "GSE18842_GSE31210":
        common_18842_31210,

    "GSE19804_GSE151101":
        common_19804_151101,

    "GSE19804_GSE31210":
        common_19804_31210,

    "GSE151101_GSE31210":
        common_151101_31210
}


for name, genes in pairwise_intersections.items():

    pairwise_file = os.path.join(
        output_folder,
        f"{name}_Common_Genes.csv"
    )


    pd.DataFrame({

        "Gene": sorted(genes)

    }).to_csv(

        pairwise_file,

        index=False
    )


# ============================================================
# 42. SAVE THREE-WAY INTERSECTIONS
# ============================================================

threeway_intersections = {

    "GSE18842_GSE19804_GSE151101":
        common_18842_19804_151101,

    "GSE18842_GSE19804_GSE31210":
        common_18842_19804_31210,

    "GSE18842_GSE151101_GSE31210":
        common_18842_151101_31210,

    "GSE19804_GSE151101_GSE31210":
        common_19804_151101_31210
}


for name, genes in threeway_intersections.items():

    threeway_file = os.path.join(
        output_folder,
        f"{name}_Common_Genes.csv"
    )


    pd.DataFrame({

        "Gene": sorted(genes)

    }).to_csv(

        threeway_file,

        index=False
    )


# ============================================================
# 43. SAVE SUMMARY
# ============================================================

summary_file = os.path.join(
    output_folder,
    "DEG_Filter_Summary_4_Datasets.csv"
)


summary = pd.DataFrame({

    "Dataset": [
        "GSE18842",
        "GSE19804",
        "GSE151101",
        "GSE31210"
    ],

    "Original_Unique_Genes": [
        dataset_statistics["GSE18842"]["Original_Genes"],
        dataset_statistics["GSE19804"]["Original_Genes"],
        dataset_statistics["GSE151101"]["Original_Genes"],
        dataset_statistics["GSE31210"]["Original_Genes"]
    ],

    "Filtered_DEGs": [
        dataset_statistics["GSE18842"]["Filtered_DEGs"],
        dataset_statistics["GSE19804"]["Filtered_DEGs"],
        dataset_statistics["GSE151101"]["Filtered_DEGs"],
        dataset_statistics["GSE31210"]["Filtered_DEGs"]
    ],

    "Upregulated": [
        dataset_statistics["GSE18842"]["Upregulated"],
        dataset_statistics["GSE19804"]["Upregulated"],
        dataset_statistics["GSE151101"]["Upregulated"],
        dataset_statistics["GSE31210"]["Upregulated"]
    ],

    "Downregulated": [
        dataset_statistics["GSE18842"]["Downregulated"],
        dataset_statistics["GSE19804"]["Downregulated"],
        dataset_statistics["GSE151101"]["Downregulated"],
        dataset_statistics["GSE31210"]["Downregulated"]
    ]

})


summary.to_csv(
    summary_file,
    index=False
)


# ============================================================
# 44. CREATE 4-WAY VENN DIAGRAM
# ============================================================

print("\n")

print("=" * 75)
print("CREATING 4-WAY VENN DIAGRAM")
print("=" * 75)


# ------------------------------------------------------------
# Venn data
# ------------------------------------------------------------

venn_sets = {

    "GSE18842": genes_18842,

    "GSE19804": genes_19804,

    "GSE151101": genes_151101,

    "GSE31210": genes_31210

}


# ------------------------------------------------------------
# Create figure
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(14, 12)
)


# ------------------------------------------------------------
# Draw Venn
# ------------------------------------------------------------

venn(
    venn_sets,
    ax=ax
)


# ============================================================
# SET LABELS
# ============================================================

# Increase font size for dataset names

for text in ax.texts:

    if text is not None:

        text.set_fontsize(12)


# ============================================================
# DISTINCT COLORS
# ============================================================

venn_colors = [

    "#E74C3C",
    "#3498DB",
    "#2ECC71",
    "#F1C40F",
    "#9B59B6",
    "#E67E22",
    "#1ABC9C",
    "#E84393",
    "#34495E",
    "#95A5A6"

]


# ------------------------------------------------------------
# Apply colors
# ------------------------------------------------------------

patches = [

    patch

    for patch in ax.patches

    if patch is not None

]


for i, patch in enumerate(patches):

    patch.set_facecolor(
        venn_colors[
            i % len(venn_colors)
        ]
    )

    patch.set_alpha(0.65)

    patch.set_edgecolor(
        "black"
    )

    patch.set_linewidth(
        1.5
    )


# ============================================================
# MAKE NUMBER LABELS CLEAR
# ============================================================

for text in ax.texts:

    if text is not None:

        text.set_fontsize(12)

        text.set_fontweight(
            "bold"
        )


# ============================================================
# TITLE
# ============================================================

ax.set_title(

    "Intersection of Differentially Expressed Genes\n"
    "Across Four Datasets",

    fontsize=21,

    fontweight="bold",

    pad=25

)


# ============================================================
# FILTER INFORMATION
# ============================================================

filter_text = (

    f"DEG criteria: Adjusted P-value < "
    f"{ADJ_P_THRESHOLD} "
    f"and |logFC| ≥ "
    f"{LOGFC_THRESHOLD}"

)


ax.text(

    0.5,

    -0.04,

    filter_text,

    transform=ax.transAxes,

    ha="center",

    va="center",

    fontsize=12

)


# ============================================================
# ALL-FOUR COMMON COUNT
# ============================================================

ax.text(

    0.5,

    -0.095,

    f"Common in all four datasets: "
    f"{len(common_all_four)} genes",

    transform=ax.transAxes,

    ha="center",

    va="center",

    fontsize=15,

    fontweight="bold"

)


# ============================================================
# DATASET DEG COUNTS
# ============================================================

dataset_count_text = (

    f"GSE18842: {len(genes_18842)}    |    "

    f"GSE19804: {len(genes_19804)}    |    "

    f"GSE151101: {len(genes_151101)}    |    "

    f"GSE31210: {len(genes_31210)}"

)


ax.text(

    0.5,

    -0.15,

    dataset_count_text,

    transform=ax.transAxes,

    ha="center",

    va="center",

    fontsize=11

)


# ============================================================
# REMOVE AXIS
# ============================================================

ax.set_axis_off()


# ============================================================
# SAVE PNG
# ============================================================

venn_png_file = os.path.join(

    figures_folder,

    "DEG_4_Datasets_Venn_Diagram.png"

)


plt.savefig(

    venn_png_file,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"

)


# ============================================================
# SAVE PDF
# ============================================================

venn_pdf_file = os.path.join(

    figures_folder,

    "DEG_4_Datasets_Venn_Diagram.pdf"

)


plt.savefig(

    venn_pdf_file,

    bbox_inches="tight",

    facecolor="white"

)


# ============================================================
# SHOW FIGURE
# ============================================================

plt.show()

plt.close()


# ============================================================
# 45. FINAL OUTPUT
# ============================================================

print("\n")

print("=" * 75)
print("FILES SAVED")
print("=" * 75)


print("\nFiltered DEG folder:")
print(output_folder)


print("\nCommon DEG CSV:")
print(common_csv_file)


print("\nCommon DEG TXT:")
print(common_txt_file)


print("\nSummary:")
print(summary_file)


print("\nVenn diagram PNG:")
print(venn_png_file)


print("\nVenn diagram PDF:")
print(venn_pdf_file)


print("\n")

print("=" * 75)
print("4-DATASET DEG FILTERING + VOLCANO + VENN ANALYSIS COMPLETE")
print("=" * 75)