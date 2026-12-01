# ================================================================
# TCGA–GTEx HUB GENE VALIDATION
# SAMPLE-BY-ROW TSV VERSION
#
# ================================================================
# ANALYSES
# ================================================================
# 1. Dataset QC
# 2. TCGA vs GTEx identification
# 3. Robust scaling
# 4. Mann–Whitney U test
# 5. Benjamini–Hochberg FDR
# 6. ROC / AUC
# 7. Tumor-oriented AUC
# 8. Youden optimal cutoff
# 9. Sensitivity
# 10. Specificity
# 11. ROC figure — 2 × 4, 600 DPI
# 12. Expression boxplot — 2 × 4, 600 DPI
# 13. Complete Excel workbook
# 14. Separate CSV files
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve, roc_auc_score


# ================================================================
# 2. USER SETTINGS
# ================================================================

# ------------------------------------------------
# INPUT TSV FILE
# ------------------------------------------------

# Place the UCSC Xena TSV in data/tcga_gtex/, or override INPUT_FILE if needed.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "tcga_gtex",
    "denseDataOnlyDownload (1).tsv"
)


# ------------------------------------------------
# OUTPUT DIRECTORY
# ------------------------------------------------

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "tcga_gtex_validation")


# ------------------------------------------------
# HUB GENES
# ------------------------------------------------

GENES = [
    "ACADL",
    "FABP4",
    "BTNL9",
    "COL10A1",
    "ADH1B",
    "CFD",
    "PLIN1",
    "PLIN2"
]


# ------------------------------------------------
# STATISTICAL THRESHOLD
# ------------------------------------------------

FDR_THRESHOLD = 0.05
AUC_THRESHOLD = 0.70


# ================================================================
# 3. CREATE OUTPUT DIRECTORIES
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_DIR = os.path.join(
    OUTPUT_DIR,
    "CSV_Tables"
)

FIG_DIR = os.path.join(
    PROJECT_ROOT,
    "figures",
    "tcga_gtex_validation"
)

os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


# ================================================================
# 4. START
# ================================================================

print("=" * 80)
print("TCGA–GTEx HUB GENE VALIDATION")
print("=" * 80)

print("\nHub genes:")
print(", ".join(GENES))

print("\nInput file:")
print(INPUT_FILE)

print("\nOutput directory:")
print(os.path.abspath(OUTPUT_DIR))


# ================================================================
# 5. CHECK INPUT FILE
# ================================================================

print("\n" + "=" * 80)
print("[1/10] Checking input file...")
print("=" * 80)

if not os.path.isfile(INPUT_FILE):
    raise FileNotFoundError(
        "\nInput TSV file not found:\n"
        f"{INPUT_FILE}\n\n"
        "Place 'denseDataOnlyDownload (1).tsv' in the same folder "
        "as this script, or edit INPUT_FILE."
    )


print("Input file found successfully.")


# ================================================================
# 6. LOAD TSV
# ================================================================

print("\nLoading TSV file...")

df = pd.read_csv(
    INPUT_FILE,
    sep="\t",
    low_memory=False
)

print(
    f"Raw dataset shape: {df.shape[0]} samples × "
    f"{df.shape[1]} columns"
)


# ================================================================
# 7. DISPLAY COLUMNS
# ================================================================

print("\nAvailable columns:")

for i, col in enumerate(df.columns):
    print(f"{i}: {col}")


# ================================================================
# 8. CHECK HUB GENES
# ================================================================

print("\n" + "=" * 80)
print("[2/10] Checking hub genes...")
print("=" * 80)

missing_genes = [
    gene
    for gene in GENES
    if gene not in df.columns
]


if missing_genes:

    raise ValueError(
        "\nThe following hub genes were NOT found:\n"
        + ", ".join(missing_genes)
        + "\n\nPlease check the gene names in the TSV file."
    )


print("\nAll hub genes were found:")

for gene in GENES:
    print(f"  ✓ {gene}")


# ================================================================
# 9. SAMPLE IDENTIFICATION
# ================================================================

print("\n" + "=" * 80)
print("[3/10] Identifying TCGA and GTEx samples...")
print("=" * 80)


# ------------------------------------------------
# Primary method: _study
# ------------------------------------------------

if "_study" in df.columns:

    print("Using '_study' column for TCGA/GTEx identification.")

    study_values = (
        df["_study"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    tcga_mask = study_values.str.contains(
        "TCGA",
        na=False
    )

    gtex_mask = study_values.str.contains(
        "GTEX",
        na=False
    )


# ------------------------------------------------
# Fallback method
# ------------------------------------------------

else:

    print(
        "WARNING: '_study' column not found."
    )

    print(
        "Using sample/samples columns as fallback."
    )

    search_text = pd.Series(
        "",
        index=df.index,
        dtype="object"
    )

    for col in [
        "sample",
        "samples"
    ]:

        if col in df.columns:

            search_text = (
                search_text
                + " "
                + df[col]
                .astype(str)
            )

    search_text = (
        search_text
        .str.upper()
    )

    tcga_mask = search_text.str.contains(
        "TCGA",
        na=False
    )

    gtex_mask = search_text.str.contains(
        "GTEX",
        na=False
    )


# ================================================================
# 10. CREATE TCGA / GTEx DATASETS
# ================================================================

tcga_df = df.loc[
    tcga_mask
].copy()

gtex_df = df.loc[
    gtex_mask
].copy()


print(
    f"\nTCGA samples detected: {len(tcga_df)}"
)

print(
    f"GTEx samples detected: {len(gtex_df)}"
)


if len(tcga_df) == 0:

    raise ValueError(
        "No TCGA samples detected."
    )


if len(gtex_df) == 0:

    raise ValueError(
        "No GTEx samples detected."
    )


# ================================================================
# 11. DATASET QC
# ================================================================

print("\n" + "=" * 80)
print("[4/10] Dataset QC...")
print("=" * 80)


raw_sample_count = len(df)

tcga_count = len(tcga_df)

gtex_count = len(gtex_df)

total_analyzed = (
    tcga_count
    + gtex_count
)


# ================================================================
# SAMPLE ID
# ================================================================

if "sample" in df.columns:

    sample_ids = (
        df["sample"]
        .astype(str)
        .str.strip()
    )

elif "samples" in df.columns:

    sample_ids = (
        df["samples"]
        .astype(str)
        .str.strip()
    )

else:

    sample_ids = pd.Series(
        df.index.astype(str),
        index=df.index
    )


duplicate_sample_count = int(
    sample_ids.duplicated().sum()
)


# ================================================================
# NUMERIC CONVERSION
# ================================================================

for gene in GENES:

    df[gene] = pd.to_numeric(
        df[gene],
        errors="coerce"
    )


# Update subsets after numeric conversion
tcga_df = df.loc[
    tcga_mask
].copy()

gtex_df = df.loc[
    gtex_mask
].copy()


# ================================================================
# MISSING EXPRESSION
# ================================================================

missing_expression = int(
    df[
        GENES
    ]
    .isna()
    .sum()
    .sum()
)


# ================================================================
# QC TABLE
# ================================================================

qc_table = pd.DataFrame({

    "Metric": [

        "Raw samples",

        "TCGA samples",

        "GTEx samples",

        "Total analyzed samples",

        "Duplicate sample IDs",

        "Total missing expression values",

        "Number of hub genes"

    ],

    "Value": [

        raw_sample_count,

        tcga_count,

        gtex_count,

        total_analyzed,

        duplicate_sample_count,

        missing_expression,

        len(GENES)

    ]

})


print("\nQC SUMMARY")
print("-" * 80)

print(
    qc_table.to_string(
        index=False
    )
)


# ================================================================
# 12. CREATE EXPRESSION MATRICES
# ================================================================

print("\n" + "=" * 80)
print("[5/10] Creating expression matrices...")
print("=" * 80)


tcga_expression = (
    tcga_df[
        GENES
    ]
    .apply(
        pd.to_numeric,
        errors="coerce"
    )
)


gtex_expression = (
    gtex_df[
        GENES
    ]
    .apply(
        pd.to_numeric,
        errors="coerce"
    )
)


# ------------------------------------------------
# Add sample IDs
# ------------------------------------------------

def get_sample_id(dataframe):

    if "sample" in dataframe.columns:

        return (
            dataframe["sample"]
            .astype(str)
            .values
        )

    elif "samples" in dataframe.columns:

        return (
            dataframe["samples"]
            .astype(str)
            .values
        )

    else:

        return dataframe.index.astype(str)


tcga_sample_ids = get_sample_id(
    tcga_df
)

gtex_sample_ids = get_sample_id(
    gtex_df
)


# ------------------------------------------------
# Combined expression matrix
# ------------------------------------------------

combined_expression = pd.concat(
    [
        tcga_expression,
        gtex_expression
    ],
    axis=0
)


combined_expression.insert(
    0,
    "Group",
    (
        ["TCGA_Tumor"] * len(tcga_expression)
        +
        ["GTEx_Normal"] * len(gtex_expression)
    )
)


combined_expression.insert(
    0,
    "Sample",
    np.concatenate(
        [
            tcga_sample_ids,
            gtex_sample_ids
        ]
    )
)


print(
    f"Combined expression matrix: "
    f"{combined_expression.shape[0]} samples × "
    f"{combined_expression.shape[1]} columns"
)


# ================================================================
# 13. ROBUST SCALING
# ================================================================

print("\n" + "=" * 80)
print("[6/10] Robust scaling...")
print("=" * 80)


robust_rows = []


robust_tcga = pd.DataFrame(
    index=tcga_expression.index,
    columns=GENES,
    dtype=float
)


robust_gtex = pd.DataFrame(
    index=gtex_expression.index,
    columns=GENES,
    dtype=float
)


for gene in GENES:

    values = (
        pd.concat(
            [
                tcga_expression[gene],
                gtex_expression[gene]
            ]
        )
        .dropna()
    )


    if len(values) == 0:

        median = np.nan
        q1 = np.nan
        q3 = np.nan
        iqr = np.nan

        robust_tcga[gene] = np.nan
        robust_gtex[gene] = np.nan

    else:

        median = values.median()

        q1 = values.quantile(
            0.25
        )

        q3 = values.quantile(
            0.75
        )

        iqr = q3 - q1


        if iqr == 0 or pd.isna(iqr):

            print(
                f"WARNING: IQR = 0/NaN for {gene}"
            )

            robust_tcga[gene] = np.nan
            robust_gtex[gene] = np.nan

        else:

            robust_tcga[gene] = (
                tcga_expression[gene]
                - median
            ) / iqr

            robust_gtex[gene] = (
                gtex_expression[gene]
                - median
            ) / iqr


    robust_rows.append({

        "Gene": gene,

        "Median": median,

        "Q1": q1,

        "Q3": q3,

        "IQR": iqr

    })


robust_table = pd.DataFrame(
    robust_rows
)


print("\nROBUST SCALING PARAMETERS")
print("-" * 80)

print(
    robust_table.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ================================================================
# 14. TCGA VS GTEx MANN-WHITNEY U TEST
# ================================================================

print("\n" + "=" * 80)
print("[7/10] Mann–Whitney U test + BH-FDR...")
print("=" * 80)


stats_rows = []


for gene in GENES:

    tumor = (
        tcga_expression[gene]
        .dropna()
    )

    normal = (
        gtex_expression[gene]
        .dropna()
    )


    # ------------------------------------------------
    # Check sufficient data
    # ------------------------------------------------

    if len(tumor) == 0 or len(normal) == 0:

        stats_rows.append({

            "Gene": gene,

            "TCGA_N": len(tumor),

            "GTEx_N": len(normal),

            "TCGA_Median": np.nan,

            "GTEx_Median": np.nan,

            "Median_Difference_Tumor_minus_Normal":
                np.nan,

            "Mann_Whitney_U":
                np.nan,

            "P_value":
                np.nan,

            "Direction":
                "Insufficient data"

        })

        continue


    # ------------------------------------------------
    # Mann–Whitney U
    # ------------------------------------------------

    u_stat, p_value = mannwhitneyu(

        tumor,

        normal,

        alternative="two-sided"

    )


    tumor_median = tumor.median()

    normal_median = normal.median()


    difference = (
        tumor_median
        - normal_median
    )


    if tumor_median < normal_median:

        direction = (
            "Downregulated in tumor"
        )

    elif tumor_median > normal_median:

        direction = (
            "Upregulated in tumor"
        )

    else:

        direction = (
            "No median difference"
        )


    stats_rows.append({

        "Gene": gene,

        "TCGA_N": len(tumor),

        "GTEx_N": len(normal),

        "TCGA_Median": tumor_median,

        "GTEx_Median": normal_median,

        "Median_Difference_Tumor_minus_Normal":
            difference,

        "Mann_Whitney_U":
            u_stat,

        "P_value":
            p_value,

        "Direction":
            direction

    })


stats_table = pd.DataFrame(
    stats_rows
)


# ================================================================
# 15. BENJAMINI-HOCHBERG FDR
# ================================================================

def benjamini_hochberg(
    p_values
):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    result = np.full(
        len(p_values),
        np.nan,
        dtype=float
    )


    valid_mask = np.isfinite(
        p_values
    )

    valid_p = p_values[
        valid_mask
    ]


    if len(valid_p) == 0:

        return result


    n = len(valid_p)

    order = np.argsort(
        valid_p
    )

    ranked = valid_p[
        order
    ]


    fdr = (
        ranked
        * n
        / np.arange(
            1,
            n + 1
        )
    )


    # Make monotonic
    fdr = np.minimum.accumulate(
        fdr[::-1]
    )[::-1]


    fdr = np.minimum(
        fdr,
        1.0
    )


    valid_result = np.empty(
        n
    )

    valid_result[
        order
    ] = fdr


    result[
        valid_mask
    ] = valid_result


    return result


stats_table[
    "FDR_BH"
] = benjamini_hochberg(
    stats_table[
        "P_value"
    ].values
)


stats_table[
    "Significant_FDR_0.05"
] = (
    stats_table[
        "FDR_BH"
    ]
    < FDR_THRESHOLD
)


stats_table = stats_table[
    [
        "Gene",

        "TCGA_N",

        "GTEx_N",

        "TCGA_Median",

        "GTEx_Median",

        "Median_Difference_Tumor_minus_Normal",

        "Mann_Whitney_U",

        "P_value",

        "FDR_BH",

        "Direction",

        "Significant_FDR_0.05"

    ]
]


print("\nDIFFERENTIAL EXPRESSION")
print("-" * 80)

print(
    stats_table.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6g}"
    )
)


# ================================================================
# 16. ROC / AUC ANALYSIS
# ================================================================

print("\n" + "=" * 80)
print("[8/10] ROC / AUC analysis...")
print("=" * 80)

roc_rows = []
roc_data = {}

for gene in GENES:

    tumor = pd.to_numeric(
        tcga_expression[gene], errors="coerce"
    ).dropna()

    normal = pd.to_numeric(
        gtex_expression[gene], errors="coerce"
    ).dropna()

    if len(tumor) == 0 or len(normal) == 0:
        roc_rows.append({
            "Gene": gene,
            "Raw_AUC": np.nan,
            "Tumor_oriented_AUC": np.nan,
            "Direction": "Insufficient data",
            "Optimal_Cutoff_Expression": np.nan,
            "Sensitivity": np.nan,
            "Specificity": np.nan,
            "Youden_J": np.nan
        })
        continue

    # y = 1 -> TCGA tumor
    # y = 0 -> GTEx normal
    y_true = np.concatenate([
        np.ones(len(tumor), dtype=int),
        np.zeros(len(normal), dtype=int)
    ])

    values = np.concatenate([
        tumor.to_numpy(dtype=float),
        normal.to_numpy(dtype=float)
    ])

    # Raw AUC: higher expression predicts tumor.
    raw_auc = roc_auc_score(y_true, values)

    # Orient the score so larger values always indicate tumor.
    tumor_median = tumor.median()
    normal_median = normal.median()

    if tumor_median < normal_median:
        oriented_scores = -values
        direction = "Lower in tumor"
    elif tumor_median > normal_median:
        oriented_scores = values
        direction = "Higher in tumor"
    else:
        oriented_scores = values
        direction = "No median difference"

    oriented_auc = roc_auc_score(y_true, oriented_scores)

    fpr, tpr, thresholds = roc_curve(
        y_true,
        oriented_scores
    )

    # Remove non-finite thresholds if present.
    finite = np.isfinite(thresholds)
    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]

    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))

    best_oriented_threshold = float(thresholds[best_idx])
    sensitivity = float(tpr[best_idx])
    specificity = float(1.0 - fpr[best_idx])
    best_youden = float(youden_j[best_idx])

    # Convert the oriented cutoff back to the original expression scale.
    # If lower expression predicts tumor, oriented_score = -expression.
    if direction == "Lower in tumor":
        best_expression_cutoff = -best_oriented_threshold
    else:
        best_expression_cutoff = best_oriented_threshold

    roc_rows.append({
        "Gene": gene,
        "Raw_AUC": raw_auc,
        "Tumor_oriented_AUC": oriented_auc,
        "Direction": direction,
        "Optimal_Cutoff_Expression": best_expression_cutoff,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Youden_J": best_youden
    })

    roc_data[gene] = {
        "fpr": fpr,
        "tpr": tpr,
        "auc": oriented_auc,
        "raw_auc": raw_auc,
        "direction": direction,
        "cutoff_expression": best_expression_cutoff,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "youden_j": best_youden
    }

roc_table = pd.DataFrame(roc_rows)

print("\nROC RESULTS")
print("-" * 80)
print(
    roc_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ================================================================
# 17. FINAL VALIDATION TABLE
# ================================================================

print("\n" + "=" * 80)
print("[9/10] Creating final validation table...")
print("=" * 80)


# Merge without creating duplicate Direction columns.
# The statistical table already contains the biological direction;
# ROC direction is retained separately as ROC_Direction.
roc_for_merge = roc_table.rename(
    columns={"Direction": "ROC_Direction"}
)

final_table = pd.merge(
    stats_table,
    roc_for_merge,
    on="Gene",
    how="left"
)


# ================================================================
# AUC INTERPRETATION
# ================================================================

def classify_auc(
    auc
):

    if pd.isna(auc):

        return "Not available"

    elif auc >= 0.90:

        return "Excellent"

    elif auc >= 0.80:

        return "Good"

    elif auc >= 0.70:

        return "Acceptable"

    elif auc >= 0.60:

        return "Poor"

    else:

        return "Very poor"


final_table[
    "AUC_Interpretation"
] = (
    final_table[
        "Tumor_oriented_AUC"
    ]
    .apply(
        classify_auc
    )
)


final_table[
    "ROC_AUC_ge_0.70"
] = (
    final_table[
        "Tumor_oriented_AUC"
    ]
    >= AUC_THRESHOLD
)


final_table[
    "Strong_Validation"
] = (

    final_table[
        "Significant_FDR_0.05"
    ]

    &

    final_table[
        "ROC_AUC_ge_0.70"
    ]

)


# ------------------------------------------------
# Reorder columns
# ------------------------------------------------

final_table = final_table[
    [

        "Gene",

        "TCGA_N",

        "GTEx_N",

        "TCGA_Median",

        "GTEx_Median",

        "Median_Difference_Tumor_minus_Normal",

        "Mann_Whitney_U",

        "P_value",

        "FDR_BH",

        "Direction",

        "Significant_FDR_0.05",

        "Raw_AUC",

        "Tumor_oriented_AUC",

        "ROC_Direction",

        "Optimal_Cutoff_Expression",

        "Sensitivity",

        "Specificity",

        "Youden_J",

        "AUC_Interpretation",

        "ROC_AUC_ge_0.70",

        "Strong_Validation"

    ]
]


print("\nFINAL VALIDATION TABLE")
print("-" * 80)

print(
    final_table.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ================================================================
# 18. SAVE CSV TABLES
# ================================================================

print("\n" + "=" * 80)
print("Saving CSV files...")
print("=" * 80)


qc_table.to_csv(

    os.path.join(
        CSV_DIR,
        "01_Dataset_QC_summary.csv"
    ),

    index=False

)


robust_table.to_csv(

    os.path.join(
        CSV_DIR,
        "02_Robust_scaling_parameters.csv"
    ),

    index=False

)


stats_table.to_csv(

    os.path.join(
        CSV_DIR,
        "03_TCGA_GTEx_Mann_Whitney_BH_FDR.csv"
    ),

    index=False

)


roc_table.to_csv(

    os.path.join(
        CSV_DIR,
        "04_ROC_AUC_Youden_results.csv"
    ),

    index=False

)


final_table.to_csv(

    os.path.join(
        CSV_DIR,
        "05_Final_multi_analysis_validation_table.csv"
    ),

    index=False

)


# ================================================================
# 19. SAVE EXPRESSION MATRIX
# ================================================================

combined_expression.to_csv(

    os.path.join(
        CSV_DIR,
        "06_Hub_gene_expression_matrix.csv"
    ),

    index=False

)


# ================================================================
# 20. SAVE ROBUST-SCALED DATA
# ================================================================

robust_combined = pd.concat(

    [

        robust_tcga,

        robust_gtex

    ],

    axis=0

)


robust_combined.insert(
    0,
    "Group",
    (
        ["TCGA_Tumor"] * len(robust_tcga)
        +
        ["GTEx_Normal"] * len(robust_gtex)
    )
)


robust_combined.insert(
    0,
    "Sample",
    np.concatenate(
        [
            tcga_sample_ids,
            gtex_sample_ids
        ]
    )
)


robust_combined.to_csv(

    os.path.join(
        CSV_DIR,
        "07_Robust_scaled_expression_matrix.csv"
    ),

    index=False

)


print("CSV files saved successfully.")


# ================================================================
# 21. ROC FIGURE — 2 × 4
# ================================================================

print("\n" + "=" * 80)
print("Creating ROC figure...")
print("=" * 80)


fig, axes = plt.subplots(

    2,

    4,

    figsize=(18, 9)

)


axes = axes.flatten()


for ax, gene in zip(
    axes,
    GENES
):

    data = roc_data.get(
        gene
    )


    if data is None:

        ax.text(
            0.5,
            0.5,
            "Insufficient data",
            ha="center",
            va="center"
        )

        ax.set_title(
            f"ROC Curve — {gene}",
            fontsize=13,
            fontweight="bold"
        )

        continue


    # ------------------------------------------------
    # ROC curve
    # ------------------------------------------------

    ax.plot(

        data["fpr"],

        data["tpr"],

        linewidth=2,

        label=(
            f"AUC = "
            f"{data['auc']:.3f}"
        )

    )


    # ------------------------------------------------
    # Random classifier
    # ------------------------------------------------

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        linewidth=1,

        label="Random"

    )


    ax.set_xlim(
        0,
        1
    )


    ax.set_ylim(
        0,
        1.02
    )


    ax.set_xlabel(

        "False Positive Rate (1 − Specificity)",

        fontsize=10

    )


    ax.set_ylabel(

        "True Positive Rate (Sensitivity)",

        fontsize=10

    )


    ax.set_title(

        f"ROC Curve — {gene}",

        fontsize=13,

        fontweight="bold"

    )


    ax.legend(
        loc="lower right",
        fontsize=9
    )


    ax.grid(
        alpha=0.25
    )


plt.tight_layout(
    rect=[
        0,
        0,
        1,
        0.95
    ]
)


roc_fig_path = os.path.join(

    FIG_DIR,

    "Eight_Hub_Genes_ROC_2x4_600dpi.png"

)


plt.savefig(

    roc_fig_path,

    dpi=600,

    bbox_inches="tight"

)


plt.close()


print(
    "ROC figure saved:"
)

print(
    os.path.abspath(
        roc_fig_path
    )
)


# ================================================================
# 22. EXPRESSION BOXPLOT — 2 × 4
# ================================================================

print("\n" + "=" * 80)
print("Creating expression boxplot...")
print("=" * 80)


fig, axes = plt.subplots(

    2,

    4,

    figsize=(17, 9)

)


axes = axes.flatten()


for ax, gene in zip(
    axes,
    GENES
):

    tumor = (
        tcga_expression[gene]
        .dropna()
    )

    normal = (
        gtex_expression[gene]
        .dropna()
    )


    ax.boxplot(

        [

            tumor,

            normal

        ],

        labels=[

            "TCGA Tumor",

            "GTEx Normal"

        ],

        showfliers=False

    )


    ax.set_title(

        gene,

        fontsize=13,

        fontweight="bold"

    )


    ax.set_ylabel(

        "Expression",

        fontsize=10

    )


    ax.grid(

        axis="y",

        alpha=0.25

    )


fig.suptitle(

    "Hub Gene Expression:\n"
    "TCGA Tumor vs GTEx Normal",

    fontsize=16,

    fontweight="bold"

)


plt.tight_layout(

    rect=[

        0,

        0,

        1,

        0.94

    ]

)


boxplot_path = os.path.join(

    FIG_DIR,

    "Eight_Hub_Genes_TCGA_GTEx_Boxplots_600dpi.png"

)


plt.savefig(

    boxplot_path,

    dpi=600,

    bbox_inches="tight"

)


plt.close()


print(
    "Boxplot saved:"
)

print(
    os.path.abspath(
        boxplot_path
    )
)


# ================================================================
# 23. CREATE EXCEL WORKBOOK
# ================================================================

print("\n" + "=" * 80)
print("[10/10] Creating Excel workbook...")
print("=" * 80)


excel_path = os.path.join(

    OUTPUT_DIR,

    "TCGA_GTEx_complete_validation_results.xlsx"

)


with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:

    qc_table.to_excel(

        writer,

        sheet_name="01_QC",

        index=False

    )


    robust_table.to_excel(

        writer,

        sheet_name="02_Robust_Scaling",

        index=False

    )


    stats_table.to_excel(

        writer,

        sheet_name="03_DE_TCGA_GTEx",

        index=False

    )


    roc_table.to_excel(

        writer,

        sheet_name="04_ROC_AUC",

        index=False

    )


    final_table.to_excel(

        writer,

        sheet_name="05_Final_Validation",

        index=False

    )


    combined_expression.to_excel(

        writer,

        sheet_name="06_Expression",

        index=False

    )


    robust_combined.to_excel(

        writer,

        sheet_name="07_Robust_Scaled",

        index=False

    )


# ================================================================
# 24. FORMAT EXCEL
# ================================================================

try:

    from openpyxl import load_workbook

    from openpyxl.styles import Font, Alignment


    wb = load_workbook(
        excel_path
    )


    for ws in wb.worksheets:

        # ------------------------------------------------
        # Header formatting
        # ------------------------------------------------

        for cell in ws[1]:

            cell.font = Font(
                bold=True
            )

            cell.alignment = Alignment(
                horizontal="center"
            )


        # ------------------------------------------------
        # Freeze header row
        # ------------------------------------------------

        ws.freeze_panes = "A2"


        # ------------------------------------------------
        # Auto-width
        # ------------------------------------------------

        for column_cells in ws.columns:

            max_length = 0

            column_letter = (
                column_cells[
                    0
                ].column_letter
            )


            for cell in column_cells:

                try:

                    length = len(
                        str(
                            cell.value
                        )
                    )

                    if length > max_length:

                        max_length = length

                except Exception:

                    pass


            ws.column_dimensions[
                column_letter
            ].width = min(

                max_length + 2,

                40

            )


    wb.save(
        excel_path
    )


except Exception as e:

    print(
        "Excel formatting warning:",
        e
    )


# ================================================================
# 25. FINAL SUMMARY
# ================================================================

print("\n")
print("=" * 80)
print("FINAL VALIDATION SUMMARY")
print("=" * 80)


print(
    "\nGenes analyzed:"
)

print(
    ", ".join(GENES)
)


print(
    "\nTCGA samples:",
    tcga_count
)


print(
    "GTEx samples:",
    gtex_count
)


print(
    "Total analyzed:",
    total_analyzed
)


# ------------------------------------------------
# Significant genes
# ------------------------------------------------

significant_count = int(

    final_table[
        "Significant_FDR_0.05"
    ]
    .fillna(False)
    .sum()

)


# ------------------------------------------------
# AUC >= 0.70
# ------------------------------------------------

auc_count = int(

    final_table[
        "ROC_AUC_ge_0.70"
    ]
    .fillna(False)
    .sum()

)


# ------------------------------------------------
# Strong validation
# ------------------------------------------------

strong_count = int(

    final_table[
        "Strong_Validation"
    ]
    .fillna(False)
    .sum()

)


print(
    "\nSignificant genes "
    "(FDR < 0.05):",
    significant_count,
    "/",
    len(GENES)
)


print(
    "Genes with AUC >= 0.70:",
    auc_count,
    "/",
    len(GENES)
)


print(
    "Strongly validated:",
    strong_count,
    "/",
    len(GENES)
)


# ================================================================
# 26. PRINT AUC RESULTS
# ================================================================

print(
    "\nTumor-oriented AUC:"
)


for _, row in final_table.iterrows():

    auc_value = row[
        "Tumor_oriented_AUC"
    ]

    if pd.isna(auc_value):

        print(
            f"{row['Gene']}: NA"
        )

    else:

        print(
            f"{row['Gene']}: "
            f"{auc_value:.4f}"
        )


# ================================================================
# 27. OUTPUT LOCATIONS
# ================================================================

print("\n")
print("=" * 80)
print("OUTPUT FILES")
print("=" * 80)


print(
    "\nExcel:"
)

print(
    os.path.abspath(
        excel_path
    )
)


print(
    "\nFigures:"
)

print(
    os.path.abspath(
        roc_fig_path
    )
)

print(
    os.path.abspath(
        boxplot_path
    )
)


print(
    "\nCSV tables:"
)


for filename in sorted(
    os.listdir(
        CSV_DIR
    )
):

    print(
        os.path.abspath(
            os.path.join(
                CSV_DIR,
                filename
            )
        )
    )


print("\n")
print("=" * 80)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 80)