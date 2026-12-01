# ============================================================
# High-Risk nsSNP Filtering – OPTION 2 (Broad)
# ============================================================

from pathlib import Path
import pandas as pd
import re


# ============================================================
# 1. INPUT & OUTPUT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "variants"
OUTPUT_DIR = PROJECT_ROOT / "results" / "nssnp_filtering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

input_file = DATA_DIR / "mart_export (1).txt"


# ============================================================
# 2. OUTPUT FILES
# ============================================================

output_csv = OUTPUT_DIR / "High_Risk_nsSNPs_Option2.csv"

output_xlsx = OUTPUT_DIR / "High_Risk_nsSNPs_Option2.xlsx"


# ============================================================
# 3. READ DATA
# ============================================================

df = pd.read_csv(
    input_file,
    sep="\t",
    dtype=str,
    low_memory=False
)

print("=" * 70)
print("Original dataset shape:", df.shape)
print("=" * 70)


# ============================================================
# 4. CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()

# Remove accidental duplicate column names if any
df = df.loc[:, ~df.columns.duplicated()]

# Clean values
for col in df.columns:
    df[col] = df[col].astype(str).str.strip()


# ============================================================
# 5. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Variant name",
    "Clinical significance",
    "Gene stable ID",
    "Gene Name",
    "PolyPhen prediction",
    "PolyPhen score",
    "SIFT prediction",
    "SIFT score",
    "Protein allele",
    "Transcript stable ID",
    "Variant consequence",
    "Chromosome/scaffold name",
    "Chromosome/scaffold position start (bp)",
    "Chromosome/scaffold position end (bp)"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("\nERROR: The following required columns are missing:")
    for col in missing_columns:
        print(" -", col)
    raise SystemExit


# ============================================================
# 6. CONVERT SCORES TO NUMERIC
# ============================================================

df["SIFT score"] = pd.to_numeric(
    df["SIFT score"],
    errors="coerce"
)

df["PolyPhen score"] = pd.to_numeric(
    df["PolyPhen score"],
    errors="coerce"
)


# ============================================================
# 7. FILTER 1 — SIFT SCORE
# ============================================================

sift_score_filter = (
    df["SIFT score"] <= 0.05
)


# ============================================================
# 8. FILTER 2 — SIFT PREDICTION
# ============================================================

sift_prediction_filter = (
    df["SIFT prediction"]
    .str.lower()
    .str.strip()
    .eq("deleterious")
)


# ============================================================
# 9. FILTER 3 — POLYPHEN-2
#
# Probably damaging OR Possibly damaging
# ============================================================

polyphen_prediction = (
    df["PolyPhen prediction"]
    .str.lower()
    .str.strip()
)

polyphen_filter = (
    polyphen_prediction.isin([
        "probably damaging",
        "possibly damaging"
    ])
)


# ============================================================
# 10. FILTER 4 — CLINVAR
#
# Pathogenic
# Likely pathogenic
# Benign
# ============================================================

clinical = (
    df["Clinical significance"]
    .str.lower()
    .str.strip()
)

# Match exact clinical classifications or classifications
# appearing in combined annotations.

clinvar_filter = (
    clinical.str.contains(
        r"(^|[;,| ])pathogenic($|[;,| ])",
        regex=True,
        na=False
    )
    |
    clinical.str.contains(
        r"(^|[;,| ])likely pathogenic($|[;,| ])",
        regex=True,
        na=False
    )
    |
    clinical.str.contains(
        r"(^|[;,| ])benign($|[;,| ])",
        regex=True,
        na=False
    )
)


# ============================================================
# 11. FILTER 5 — MISSENSE VARIANT
# ============================================================

consequence_filter = (
    df["Variant consequence"]
    .str.lower()
    .str.contains(
        "missense_variant",
        na=False
    )
)


# ============================================================
# 12. APPLY ALL FILTERS
# ============================================================

filtered_df = df[
    sift_score_filter
    &
    sift_prediction_filter
    &
    polyphen_filter
    &
    clinvar_filter
    &
    consequence_filter
].copy()


# ============================================================
# 13. REMOVE EXACT DUPLICATES
# ============================================================

filtered_df = filtered_df.drop_duplicates()


# ============================================================
# 14. AMINO ACID 1-LETTER → 3-LETTER
# ============================================================

aa_map = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "E": "Glu",
    "Q": "Gln",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val"
}


def convert_protein_allele(value):

    if pd.isna(value):
        return value

    value = str(value).strip()

    if "/" in value:

        parts = value.split("/")

        converted = []

        for aa in parts:

            aa = aa.strip().upper()

            if aa in aa_map:
                converted.append(aa_map[aa])
            else:
                converted.append(aa)

        return "/".join(converted)

    return value


filtered_df["Amino Acid Change"] = (
    filtered_df["Protein allele"]
    .apply(convert_protein_allele)
)


# ============================================================
# 15. SELECT PUBLICATION-USEFUL COLUMNS
#
# IMPORTANT:
# No duplicate columns here.
# ============================================================

publication_columns = [
    "Gene Name",
    "Variant name",
    "Amino Acid Change",
    "Clinical significance",
    "PolyPhen prediction",
    "PolyPhen score",
    "SIFT prediction",
    "SIFT score",
    "Variant consequence",
    "Gene stable ID",
    "Transcript stable ID",
    "Chromosome/scaffold name",
    "Chromosome/scaffold position start (bp)",
    "Chromosome/scaffold position end (bp)"
]


result_df = filtered_df[publication_columns].copy()


# ============================================================
# 16. RENAME COLUMNS
# ============================================================

rename_columns = {
    "Gene Name": "Gene Symbol / ID",
    "Variant name": "Variant ID",
    "Clinical significance": "Clinical Significance",
    "PolyPhen prediction": "PolyPhen-2 Prediction",
    "PolyPhen score": "PolyPhen-2 Score",
    "SIFT prediction": "SIFT Prediction",
    "SIFT score": "SIFT Score",
    "Variant consequence": "Variant Consequence",
    "Gene stable ID": "Gene Stable ID",
    "Transcript stable ID": "Transcript Stable ID",
    "Chromosome/scaffold name": "Chromosome",
    "Chromosome/scaffold position start (bp)": "Start Position (bp)",
    "Chromosome/scaffold position end (bp)": "End Position (bp)"
}

result_df = result_df.rename(
    columns=rename_columns
)


# ============================================================
# 17. FINAL SAFETY CHECK
#
# Make absolutely sure there are no duplicate columns.
# ============================================================

if result_df.columns.duplicated().any():

    duplicated_columns = (
        result_df.columns[
            result_df.columns.duplicated()
        ].tolist()
    )

    print("\nWARNING: Duplicate columns detected:")
    print(duplicated_columns)

    # Keep first occurrence only
    result_df = result_df.loc[
        :,
        ~result_df.columns.duplicated()
    ]


# ============================================================
# 18. SORT RESULTS
# ============================================================

sort_columns = [
    "Gene Symbol / ID",
    "SIFT Score",
    "PolyPhen-2 Score"
]

result_df = result_df.sort_values(
    by=sort_columns,
    ascending=[True, True, False]
)


# ============================================================
# 19. RESET INDEX
# ============================================================

result_df = result_df.reset_index(drop=True)


# ============================================================
# 20. SAVE CSV
# ============================================================

result_df.to_csv(
    output_csv,
    index=False
)


# ============================================================
# 21. SAVE EXCEL
# ============================================================

result_df.to_excel(
    output_xlsx,
    index=False
)


# ============================================================
# 22. BASIC RESULT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OPTION 2 – BROAD FILTER RESULTS")
print("=" * 70)

print("\nFiltering criteria:")
print("1. SIFT score <= 0.05")
print("2. SIFT prediction = Deleterious")
print("3. PolyPhen-2 = Probably damaging OR Possibly damaging")
print("4. ClinVar = Pathogenic OR Likely pathogenic OR Benign")
print("5. Variant consequence = missense_variant")

print("\nOriginal variants :", len(df))
print("Filtered variants :", len(result_df))


# ============================================================
# 23. GENE-WISE VARIANT COUNT
# ============================================================

print("\n" + "-" * 70)
print("Gene-wise variant count")
print("-" * 70)

if len(result_df) > 0:

    gene_counts = (
        result_df["Gene Symbol / ID"]
        .value_counts()
        .sort_index()
    )

    print(gene_counts.to_string())

else:

    print("No variants found.")


# ============================================================
# 24. POLYPHEN DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("PolyPhen-2 distribution")
print("-" * 70)

if len(result_df) > 0:

    polyphen_counts = (
        result_df["PolyPhen-2 Prediction"]
        .value_counts()
    )

    print(polyphen_counts.to_string())

else:

    print("No variants found.")


# ============================================================
# 25. CLINVAR DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("Clinical significance distribution")
print("-" * 70)

if len(result_df) > 0:

    clinical_counts = (
        result_df["Clinical Significance"]
        .value_counts()
    )

    print(clinical_counts.to_string())

else:

    print("No variants found.")


# ============================================================
# 26. SIFT DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("SIFT prediction distribution")
print("-" * 70)

if len(result_df) > 0:

    sift_counts = (
        result_df["SIFT Prediction"]
        .value_counts()
    )

    print(sift_counts.to_string())

else:

    print("No variants found.")


# ============================================================
# 27. FINAL TABLE
# ============================================================

print("\n" + "=" * 70)
print("FINAL FILTERED VARIANTS")
print("=" * 70)

if len(result_df) > 0:

    print(
        result_df.to_string(
            index=False
        )
    )

else:

    print("No variants satisfied all Option 2 criteria.")


# ============================================================
# 28. OUTPUT FILE LOCATIONS
# ============================================================

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print("CSV :")
print(output_csv)

print("\nXLSX:")
print(output_xlsx)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)