# ================================================================
# DSigDB TOP-10 COMPOUND PRIORITIZATION FOR MOLECULAR DOCKING
# ================================================================
# Criteria:
#   1. Adjusted P-value < 0.05
#   2. Higher Combined Score = better
#   3. Higher hub-gene overlap = better
#   4. Higher Odds Ratio = supportive
#
# Final ranking:
#   Adjusted P-value       = 40%
#   Combined Score         = 30%
#   Hub-gene overlap       = 25%
#   Odds Ratio             = 5%
#
# ================================================================

from pathlib import Path
import re
import numpy as np
import pandas as pd


# ================================================================
# USER SETTINGS
# ================================================================

# ------------------------------------------------
# INPUT FILE PATH (PORTABLE REPO-RELATIVE PATH)
# ------------------------------------------------
# Place your Enrichr DSigDB export table in:
#   data/drug_repurposing/DSigDB_table.txt
# ------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "drug_repurposing" / "DSigDB_table.txt"
)


# ------------------------------------------------
# OUTPUT FOLDER
# ------------------------------------------------
OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "dsigdb_prioritization"
)


# ------------------------------------------------
# ANALYSIS SETTINGS
# ------------------------------------------------
ADJ_P_CUTOFF = 0.05
TOP_N = 10


# ================================================================
# HUB GENES
# ================================================================

HUB_GENES = {
    "ACADL",
    "FABP4",
    "BTNL9",
    "COL10A1",
    "ADH1B",
    "CFD",
    "PLIN1",
    "PLIN2"
}


# ================================================================
# RANKING WEIGHTS
# ================================================================

WEIGHT_ADJ_P = 0.40
WEIGHT_COMBINED_SCORE = 0.30
WEIGHT_OVERLAP = 0.25
WEIGHT_ODDS_RATIO = 0.05


# ================================================================
# FUNCTIONS
# ================================================================

def parse_overlap(overlap):

    match = re.match(
        r"^\s*(\d+)\s*/\s*(\d+)\s*$",
        str(overlap)
    )

    if not match:
        return np.nan, np.nan

    return int(match.group(1)), int(match.group(2))


# ------------------------------------------------
# Convert DSigDB term into compound name
# ------------------------------------------------

def canonicalize_compound(term):

    s = str(term).strip()

    patterns = [

        # Connectivity Map / cell-line signatures
        r"\s+PC3\s+UP\s*$",
        r"\s+PC3\s+DOWN\s*$",

        r"\s+HL60\s+UP\s*$",
        r"\s+HL60\s+DOWN\s*$",

        r"\s+MCF7\s+UP\s*$",
        r"\s+MCF7\s+DOWN\s*$",

        # BOSS
        r"\s+BOSS\s*$",

        # TTD / CTD identifiers
        r"\s+TTD\s+\d+\s*$",
        r"\s+CTD\s+\d+\s*$",
    ]

    for pattern in patterns:

        s = re.sub(
            pattern,
            "",
            s,
            flags=re.IGNORECASE
        )

    # Remove extra spaces
    s = re.sub(
        r"\s+",
        " ",
        s
    ).strip()

    return s


# ------------------------------------------------
# Parse gene column
# ------------------------------------------------

def genes_from_cell(cell):

    if pd.isna(cell):
        return []

    return [
        gene.strip().upper()
        for gene in str(cell).split(";")
        if gene.strip()
    ]


# ------------------------------------------------
# Higher value = better
# ------------------------------------------------

def percentile_desc(series):

    return series.rank(
        method="average",
        pct=True,
        ascending=True
    )


# ------------------------------------------------
# Lower value = better
# ------------------------------------------------

def percentile_asc(series):

    return series.rank(
        method="average",
        pct=True,
        ascending=False
    )


# ================================================================
# MAIN ANALYSIS
# ================================================================

def main():

    print("\n")
    print("=" * 100)
    print("DSigDB TOP-10 DOCKING CANDIDATE PRIORITIZATION")
    print("=" * 100)


    # ============================================================
    # CHECK INPUT FILE
    # ============================================================

    print("\nChecking input file...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            "\n\nINPUT FILE NOT FOUND!\n"
            "Please check the path below:\n\n"
            f"{INPUT_FILE}\n\n"
            "Make sure the filename and extension are correct."
        )

    print("Input file found:")
    print(INPUT_FILE)


    # ============================================================
    # CREATE OUTPUT DIRECTORY
    # ============================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ============================================================
    # LOAD DSigDB
    # ============================================================

    print("\nLoading DSigDB table...")

    df = pd.read_csv(
        INPUT_FILE,
        sep="\t"
    )


    # ------------------------------------------------
    # Clean column names
    # ------------------------------------------------

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]


    print("\nColumns detected:")
    print(list(df.columns))


    # ============================================================
    # REQUIRED COLUMNS
    # ============================================================

    required_columns = {
        "Term",
        "Overlap",
        "P-value",
        "Adjusted P-value",
        "Odds Ratio",
        "Combined Score",
        "Genes"
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:

        raise ValueError(
            "\nMissing required columns:\n"
            + "\n".join(
                sorted(missing)
            )
        )


    # ============================================================
    # NUMERIC CONVERSION
    # ============================================================

    numeric_columns = [
        "P-value",
        "Adjusted P-value",
        "Odds Ratio",
        "Combined Score"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


    # ============================================================
    # PARSE OVERLAP
    # ============================================================

    parsed_overlap = (
        df["Overlap"]
        .apply(parse_overlap)
    )

    df["Overlap_Count"] = (
        parsed_overlap
        .apply(lambda x: x[0])
    )

    df["Term_Size"] = (
        parsed_overlap
        .apply(lambda x: x[1])
    )


    # ============================================================
    # CALCULATE ACTUAL HUB-GENE OVERLAP
    # ============================================================

    df["Genes_List"] = (
        df["Genes"]
        .apply(genes_from_cell)
    )


    df["Hub_Overlap_Genes"] = (
        df["Genes_List"]
        .apply(
            lambda genes:
            sorted(
                set(genes)
                & HUB_GENES
            )
        )
    )


    df["Hub_Overlap_Count"] = (
        df["Hub_Overlap_Genes"]
        .str.len()
    )


    # ============================================================
    # FILTER SIGNIFICANT DSIGDB TERMS
    # ============================================================
    #
    # Conditions:
    #
    # Adjusted P < 0.05
    # Combined Score available
    # At least one of our hub genes is present
    #
    # ============================================================

    significant = df[
        (
            df["Adjusted P-value"]
            < ADJ_P_CUTOFF
        )
        &
        df["Adjusted P-value"].notna()
        &
        df["Combined Score"].notna()
        &
        df["Hub_Overlap_Count"].gt(0)
    ].copy()


    if significant.empty:

        raise ValueError(
            "No significant DSigDB terms passed the filters."
        )


    print("\nSignificant DSigDB rows:")
    print(len(significant))


    # ============================================================
    # STANDARDIZE COMPOUND NAME
    # ============================================================

    significant["Compound"] = (
        significant["Term"]
        .apply(canonicalize_compound)
    )


    significant["Compound_Key"] = (
        significant["Compound"]
        .str.upper()
        .str.strip()
    )


    # ============================================================
    # REMOVE DUPLICATE DATABASE VARIANTS
    # ============================================================
    #
    # Example:
    #
    # Pioglitazone PC3 UP
    # Pioglitazone CTD 00002515
    #
    # Both become:
    #
    # Pioglitazone
    #
    # ============================================================

    significant = significant.sort_values(

        by=[
            "Adjusted P-value",
            "Hub_Overlap_Count",
            "Combined Score",
            "Odds Ratio"
        ],

        ascending=[
            True,
            False,
            False,
            False
        ],

        kind="mergesort"
    )


    unique = (
        significant
        .drop_duplicates(
            subset="Compound_Key",
            keep="first"
        )
        .copy()
    )


    print("Unique compounds:")
    print(len(unique))


    # ============================================================
    # RANK SCORE 1
    # ADJUSTED P-VALUE
    #
    # Lower adjusted P-value = better
    # ============================================================

    unique["AdjP_RankScore"] = (
        percentile_asc(
            unique["Adjusted P-value"]
        )
    )


    # ============================================================
    # RANK SCORE 2
    # COMBINED SCORE
    #
    # Higher Combined Score = better
    # ============================================================

    unique["CombinedScore_RankScore"] = (
        percentile_desc(
            unique["Combined Score"]
        )
    )


    # ============================================================
    # RANK SCORE 3
    # HUB GENE OVERLAP
    #
    # More hub genes = better
    # ============================================================

    unique["Overlap_RankScore"] = (
        percentile_desc(
            unique["Hub_Overlap_Count"]
        )
    )


    # ============================================================
    # RANK SCORE 4
    # ODDS RATIO
    #
    # Higher Odds Ratio = better
    # ============================================================

    unique["OddsRatio_RankScore"] = (
        percentile_desc(
            unique["Odds Ratio"]
        )
    )


    # ============================================================
    # FINAL PRIORITY SCORE
    # ============================================================

    unique["Priority_Score"] = (

        WEIGHT_ADJ_P
        * unique["AdjP_RankScore"]

        +

        WEIGHT_COMBINED_SCORE
        * unique["CombinedScore_RankScore"]

        +

        WEIGHT_OVERLAP
        * unique["Overlap_RankScore"]

        +

        WEIGHT_ODDS_RATIO
        * unique["OddsRatio_RankScore"]
    )


    # ============================================================
    # FINAL SORTING
    # ============================================================

    unique = unique.sort_values(

        by=[
            "Priority_Score",
            "Hub_Overlap_Count",
            "Combined Score",
            "Adjusted P-value"
        ],

        ascending=[
            False,
            False,
            False,
            True
        ],

        kind="mergesort"
    ).reset_index(drop=True)


    # ============================================================
    # PRIORITY RANK
    # ============================================================

    unique["Priority_Rank"] = (
        np.arange(
            1,
            len(unique) + 1
        )
    )


    # ============================================================
    # TOP 10
    # ============================================================

    top10 = (
        unique
        .head(TOP_N)
        .copy()
    )


    # ============================================================
    # FORMAT HUB GENES
    # ============================================================

    top10["Hub_Overlap_Genes"] = (
        top10["Hub_Overlap_Genes"]
        .apply(
            lambda x:
            ";".join(x)
        )
    )


    # ============================================================
    # KEEP ORIGINAL DSIGDB TERM
    # ============================================================

    top10["Original_DSigDB_Term"] = (
        top10["Term"]
    )


    # ============================================================
    # TOP 10 FINAL TABLE
    # ============================================================

    top10 = top10[
        [
            "Priority_Rank",
            "Compound",
            "Original_DSigDB_Term",
            "Hub_Overlap_Count",
            "Hub_Overlap_Genes",
            "Overlap",
            "P-value",
            "Adjusted P-value",
            "Odds Ratio",
            "Combined Score",
            "Priority_Score"
        ]
    ]


    # ============================================================
    # ALL FILTERED UNIQUE COMPOUNDS
    # ============================================================

    all_filtered = unique.copy()


    all_filtered["Hub_Overlap_Genes"] = (
        all_filtered["Hub_Overlap_Genes"]
        .apply(
            lambda x:
            ";".join(x)
        )
    )


    all_filtered = all_filtered[
        [
            "Priority_Rank",
            "Compound",
            "Term",
            "Hub_Overlap_Count",
            "Hub_Overlap_Genes",
            "Overlap",
            "P-value",
            "Adjusted P-value",
            "Odds Ratio",
            "Combined Score",
            "AdjP_RankScore",
            "CombinedScore_RankScore",
            "Overlap_RankScore",
            "OddsRatio_RankScore",
            "Priority_Score"
        ]
    ]


    all_filtered = (
        all_filtered
        .rename(
            columns={
                "Term":
                "Original_DSigDB_Term"
            }
        )
    )


    # ============================================================
    # OUTPUT FILES
    # ============================================================

    top10_csv = (
        OUTPUT_DIR
        / "DSigDB_Top10_Docking_Candidates.csv"
    )


    all_csv = (
        OUTPUT_DIR
        / "DSigDB_All_Significant_Unique_Compounds.csv"
    )


    excel_file = (
        OUTPUT_DIR
        / "DSigDB_Docking_Candidate_Prioritization.xlsx"
    )


    # ============================================================
    # SAVE TOP 10 CSV
    # ============================================================

    top10.to_csv(
        top10_csv,
        index=False
    )


    # ============================================================
    # SAVE ALL FILTERED CSV
    # ============================================================

    all_filtered.to_csv(
        all_csv,
        index=False
    )


    # ============================================================
    # METHOD SUMMARY
    # ============================================================

    summary = pd.DataFrame({

        "Parameter": [

            "Input file",

            "Adjusted P-value cutoff",

            "Number of significant rows",

            "Number of unique compounds",

            "Number of final candidates",

            "Hub genes",

            "Ranking logic",

            "Adjusted P-value weight",

            "Combined Score weight",

            "Hub overlap weight",

            "Odds Ratio weight"
        ],

        "Value": [

            str(INPUT_FILE),

            ADJ_P_CUTOFF,

            len(significant),

            len(unique),

            len(top10),

            ";".join(
                sorted(HUB_GENES)
            ),

            (
                "Lower Adj P + "
                "higher Combined Score + "
                "higher hub overlap + "
                "higher Odds Ratio"
            ),

            WEIGHT_ADJ_P,

            WEIGHT_COMBINED_SCORE,

            WEIGHT_OVERLAP,

            WEIGHT_ODDS_RATIO
        ]
    })


    # ============================================================
    # SAVE EXCEL WORKBOOK
    # ============================================================

    with pd.ExcelWriter(
        excel_file,
        engine="openpyxl"
    ) as writer:

        # ------------------------------
        # TOP 10
        # ------------------------------

        top10.to_excel(
            writer,
            sheet_name="Top10_Docking",
            index=False
        )


        # ------------------------------
        # ALL UNIQUE
        # ------------------------------

        all_filtered.to_excel(
            writer,
            sheet_name="All_Filtered_Unique",
            index=False
        )


        # ------------------------------
        # SIGNIFICANT RAW ROWS
        # ------------------------------

        significant_export = (
            significant
            .drop(
                columns=[
                    "Genes_List"
                ],
                errors="ignore"
            )
            .copy()
        )


        significant_export.to_excel(
            writer,
            sheet_name="Significant_Rows",
            index=False
        )


        # ------------------------------
        # METHOD SUMMARY
        # ------------------------------

        summary.to_excel(
            writer,
            sheet_name="Method_Summary",
            index=False
        )


    # ============================================================
    # FORMAT EXCEL
    # ============================================================

    from openpyxl import load_workbook
    from openpyxl.styles import Font, Alignment


    workbook = load_workbook(
        excel_file
    )


    for worksheet in workbook.worksheets:

        # Freeze header
        worksheet.freeze_panes = "A2"


        # Header formatting
        for cell in worksheet[1]:

            cell.font = Font(
                bold=True
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )


        # Column widths
        for column in worksheet.columns:

            max_length = 0

            column_letter = (
                column[0]
                .column_letter
            )

            for cell in column:

                value = (
                    ""
                    if cell.value is None
                    else str(cell.value)
                )

                max_length = max(
                    max_length,
                    len(value)
                )


            worksheet.column_dimensions[
                column_letter
            ].width = min(

                max(
                    max_length + 2,
                    12
                ),

                45
            )


    workbook.save(
        excel_file
    )


    # ============================================================
    # PRINT FINAL RESULT
    # ============================================================

    print("\n")
    print("=" * 100)
    print("FINAL TOP 10 DOCKING CANDIDATES")
    print("=" * 100)


    print(
        top10[
            [
                "Priority_Rank",
                "Compound",
                "Hub_Overlap_Count",
                "Hub_Overlap_Genes",
                "Adjusted P-value",
                "Combined Score",
                "Priority_Score"
            ]
        ].to_string(
            index=False
        )
    )


    print("\n")
    print("=" * 100)
    print("OUTPUT FILES")
    print("=" * 100)

    print("\nTop 10 CSV:")
    print(top10_csv)

    print("\nAll significant unique compounds:")
    print(all_csv)

    print("\nExcel workbook:")
    print(excel_file)

    print("\n")
    print("=" * 100)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 100)


# ================================================================
# RUN
# ================================================================

if __name__ == "__main__":
    main()