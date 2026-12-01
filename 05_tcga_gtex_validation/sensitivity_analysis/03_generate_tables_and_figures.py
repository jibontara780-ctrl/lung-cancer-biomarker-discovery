#!/usr/bin/env python3
"""
Generate publication-ready CSV tables, formatted Excel workbook,
academic three-line Word document (.docx), 600 DPI PNG/PDF figures,
and comprehensive Manuscript_Numbers_Summary.txt for Major Comment 3.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from sklearn.metrics import roc_curve

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "tcga_sensitivity"
TABLES_DIR = PROJECT_DIR / "results" / "tcga_sensitivity"
FIGURES_DIR = PROJECT_DIR / "figures" / "tcga_sensitivity"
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


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure file and stdout logging."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_tables_and_figures")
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


def format_sci_or_dec(val: float) -> str:
    """Format P-values and FDRs cleanly for publication tables and text."""
    if pd.isna(val):
        return "NA"
    if val == 0.0:
        return "< 1.00e-300"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def format_sig_stars(fdr: float) -> str:
    """Convert BH-FDR into standard significance stars."""
    if fdr < 0.001:
        return "***"
    if fdr < 0.01:
        return "**"
    if fdr < 0.05:
        return "*"
    return "ns"


def build_csv_tables(
    counts_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Construct and write the 5 required CSV tables in tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Table 01: Sample counts
    t01 = counts_df.copy()
    t01.to_csv(TABLES_DIR / "01_Sample_Counts_by_Source_Histology.csv", index=False)

    # Table 02: Combined TCGA-Only Sensitivity
    t02_cols = [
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
    t02 = comp_df[comp_df["Comparison_ID"] == "TCGA_Only_Combined"][t02_cols].copy()
    t02.to_csv(TABLES_DIR / "02_TCGA_Only_Combined_Sensitivity.csv", index=False)

    # Table 03: Stratified TCGA-LUAD & TCGA-LUSC Sensitivity
    t03 = comp_df[comp_df["Comparison_ID"].isin(["TCGA_LUAD_Only", "TCGA_LUSC_Only"])].copy()
    t03["Histology_Stratum"] = t03["Comparison_ID"].map(
        {"TCGA_LUAD_Only": "TCGA-LUAD", "TCGA_LUSC_Only": "TCGA-LUSC"}
    )
    t03 = t03[["Histology_Stratum"] + t02_cols].copy()
    t03.to_csv(TABLES_DIR / "03_TCGA_LUAD_and_LUSC_Stratified_Sensitivity.csv", index=False)

    # Table 04: Matched-Pair Wilcoxon Sensitivity
    t04_cols = [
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
    t04 = paired_df[t04_cols].copy()
    t04.to_csv(TABLES_DIR / "04_TCGA_Matched_Pairs_Wilcoxon_Sensitivity.csv", index=False)

    # Table 05: Side-by-side comparison across TCGA-GTEx, TCGA-Combined, TCGA-LUAD, TCGA-LUSC
    def subset_indexed(cid: str) -> pd.DataFrame:
        return comp_df[comp_df["Comparison_ID"] == cid].set_index("Gene")

    ref = subset_indexed("TCGA_vs_GTEx_Reference")
    comb = subset_indexed("TCGA_Only_Combined")
    luad = subset_indexed("TCGA_LUAD_Only")
    lusc = subset_indexed("TCGA_LUSC_Only")

    rows_05 = []
    for g in GENES:
        d_ref = ref.loc[g, "Direction"]
        d_comb = comb.loc[g, "Direction"]
        d_luad = luad.loc[g, "Direction"]
        d_lusc = lusc.loc[g, "Direction"]
        consistent = len({d_ref, d_comb, d_luad, d_lusc}) == 1
        auc_ref = float(ref.loc[g, "ROC_AUC"])
        auc_comb = float(comb.loc[g, "ROC_AUC"])
        rows_05.append(
            {
                "Gene": g,
                "Direction_TCGA_GTEx": d_ref,
                "Direction_TCGA_Combined": d_comb,
                "Direction_TCGA_LUAD": d_luad,
                "Direction_TCGA_LUSC": d_lusc,
                "Direction_Consistent_All_Cohorts": "Yes" if consistent else "No",
                "TCGA_GTEx_AUC": auc_ref,
                "TCGA_GTEx_AUC_95CI": ref.loc[g, "AUC_95CI"],
                "TCGA_GTEx_FDR": float(ref.loc[g, "BH_FDR"]),
                "TCGA_Combined_AUC": auc_comb,
                "TCGA_Combined_AUC_95CI": comb.loc[g, "AUC_95CI"],
                "TCGA_Combined_FDR": float(comb.loc[g, "BH_FDR"]),
                "Delta_AUC_TCGA_Combined_minus_GTEx": auc_comb - auc_ref,
                "TCGA_LUAD_AUC": float(luad.loc[g, "ROC_AUC"]),
                "TCGA_LUAD_AUC_95CI": luad.loc[g, "AUC_95CI"],
                "TCGA_LUAD_FDR": float(luad.loc[g, "BH_FDR"]),
                "TCGA_LUSC_AUC": float(lusc.loc[g, "ROC_AUC"]),
                "TCGA_LUSC_AUC_95CI": lusc.loc[g, "AUC_95CI"],
                "TCGA_LUSC_FDR": float(lusc.loc[g, "BH_FDR"]),
            }
        )
    t05 = pd.DataFrame(rows_05)
    t05.to_csv(TABLES_DIR / "05_Comparison_TCGA_GTEx_vs_TCGA_Only_AUC.csv", index=False)

    return {
        "01_Sample_Counts": t01,
        "02_TCGA_Combined": t02,
        "03_LUAD_LUSC_Stratified": t03,
        "04_Matched_Pairs": t04,
        "05_AUC_Comparison": t05,
    }


def export_formatted_excel(sheets: Dict[str, pd.DataFrame], out_path: Path) -> None:
    """Write a cleanly formatted multi-sheet Excel workbook."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    zebra_fill = PatternFill(start_color="F5F8FC", end_color="F5F8FC", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="000000")
    bold_font = Font(name="Calibri", size=10, bold=True, color="000000")
    thin_side = Side(border_style="thin", color="D0D7DE")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for sheet_name, df in sheets.items():
        ws = wb.create_sheet(title=sheet_name)
        ws.freeze_panes = "A2"

        headers = list(df.columns)
        for col_idx, col_name in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col_idx, value=col_name)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 28

        for row_idx, (_, row) in enumerate(df.iterrows(), start=2):
            use_zebra = (row_idx % 2 == 1)
            for col_idx, col_name in enumerate(headers, start=1):
                val = row[col_name]
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = float(val)
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                is_key = col_name in {"Gene", "Cohort", "Histology_Stratum", "Stratum"}
                cell.font = bold_font if is_key else body_font
                if use_zebra:
                    cell.fill = zebra_fill
                cell.border = cell_border

                if isinstance(val, int):
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif isinstance(val, float):
                    if any(tok in col_name for tok in ["P_Value", "FDR"]):
                        cell.number_format = "0.00E+00"
                    elif "MWU_U" in col_name or "Wilcoxon_W" in col_name:
                        cell.number_format = "#,##0.0"
                    elif "Pct_" in col_name:
                        cell.number_format = "0.0"
                    else:
                        cell.number_format = "0.000"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    horiz = "center" if ("95CI" in col_name or "Consistent" in col_name) else "left"
                    cell.alignment = Alignment(horizontal=horiz, vertical="center")

        # Auto-fit columns cleanly
        for col_idx, col_name in enumerate(headers, start=1):
            max_len = len(str(col_name))
            for row_idx in range(2, len(df) + 2):
                cell_val = ws.cell(row=row_idx, column=col_idx).value
                if isinstance(cell_val, float):
                    disp_len = 10
                else:
                    disp_len = len(str(cell_val)) if cell_val is not None else 0
                if disp_len > max_len:
                    max_len = disp_len
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 42)

    wb.save(out_path)


def set_run_tnr(run, size_pt: float = 10.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    """Enforce Times New Roman font across ASCII, hAnsi, EastAsia, and CS XML attributes."""
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), "Times New Roman")


def set_cell_margins(cell, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
    """Set compact academic cell padding (in dxa/twips)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is not None:
        tcPr.remove(tcMar)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def apply_three_line_borders(table, header_rows: int = 1) -> None:
    """Apply classic academic three-line table borders (no vertical or interior row lines)."""
    tblPr = table._tbl.tblPr
    existing_borders = tblPr.find(qn("w:tblBorders"))
    if existing_borders is not None:
        tblPr.remove(existing_borders)
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(tblBorders)

    n_rows = len(table.rows)
    for r_idx, row in enumerate(table.rows):
        # Repeat header on page break
        if r_idx < header_rows:
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
        # Prevent row split across pages
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))

        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            tcPr = cell._tc.get_or_add_tcPr()
            existing_tc_borders = tcPr.find(qn("w:tcBorders"))
            if existing_tc_borders is not None:
                tcPr.remove(existing_tc_borders)

            top_xml = '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>' if r_idx == 0 else '<w:top w:val="none"/>'
            if r_idx == header_rows - 1:
                bot_xml = '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            elif r_idx == n_rows - 1:
                bot_xml = '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            else:
                bot_xml = '<w:bottom w:val="none"/>'

            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f"{top_xml}{bot_xml}"
                f'<w:left w:val="none"/><w:right w:val="none"/>'
                f"</w:tcBorders>"
            )
            tcPr.append(tcBorders)


def write_cell_text(
    cell,
    text: str,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    bold: bool = False,
    italic: bool = False,
    size_pt: float = 10.0,
) -> None:
    """Populate a docx table cell in strict Times New Roman."""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.05
    run = p.add_run(text)
    set_run_tnr(run, size_pt=size_pt, bold=bold, italic=italic)


def export_publication_docx(
    counts_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create publication-ready Word document with Times New Roman 10pt three-line tables."""
    doc = Document()

    # Set default Normal style to Times New Roman 10pt
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10)

    # Use Landscape orientation so wide side-by-side Table B fits effortlessly
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11.0)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    # Document Header
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_after = Pt(4)
    r_title = title_p.add_run(
        "Supplementary Sensitivity Analysis (Major Comment 3): TCGA-Only and Histology-Stratified Validation of the Eight Hub Genes"
    )
    set_run_tnr(r_title, size_pt=12, bold=True)

    intro_p = doc.add_paragraph()
    intro_p.paragraph_format.space_after = Pt(10)
    r_intro = intro_p.add_run(
        "All expression data were extracted from the UCSC Xena Toil RNA-seq recompute matrix "
        "(TcgaTargetGtex_rsem_gene_tpm; unit: log2[TPM + 0.001]). To verify that diagnostic discrimination "
        "is not confounded by TCGA versus GTEx data-source differences, tumor versus normal comparisons "
        "were repeated strictly within TCGA using Primary Tumor (-01) and Solid Tissue Normal (-11) samples, "
        "stratified by histology (TCGA-LUAD and TCGA-LUSC), and confirmed by within-patient matched-pair Wilcoxon tests."
    )
    set_run_tnr(r_intro, size_pt=10)

    # Table A Caption
    cap_a = doc.add_paragraph()
    cap_a.paragraph_format.space_before = Pt(4)
    cap_a.paragraph_format.space_after = Pt(4)
    cap_a.paragraph_format.keep_with_next = True
    set_run_tnr(cap_a.add_run("Table A. "), size_pt=10, bold=True)
    set_run_tnr(
        cap_a.add_run(
            "Sample distribution by data source, histological subtype, and tissue class (including matched TCGA patient pairs)."
        ),
        size_pt=10,
    )

    headers_a = [
        "Cohort",
        "Data Source",
        "Histology",
        "Primary Tumor (N)",
        "Solid Tissue Normal (N)",
        "GTEx Normal Lung (N)",
        "Total Samples (N)",
        "Matched Patient Pairs (N)",
    ]
    tbl_a = doc.add_table(rows=len(counts_df) + 1, cols=len(headers_a))
    tbl_a.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_a.autofit = False

    widths_a = [Inches(1.8), Inches(1.0), Inches(2.2), Inches(1.0), Inches(1.1), Inches(1.0), Inches(0.9), Inches(0.8)]
    for col_idx, h in enumerate(headers_a):
        cell = tbl_a.rows[0].cells[col_idx]
        cell.width = widths_a[col_idx]
        align = WD_ALIGN_PARAGRAPH.RIGHT if "(N)" in h else WD_ALIGN_PARAGRAPH.LEFT
        write_cell_text(cell, h, align=align, bold=True, size_pt=10)

    for r_idx, (_, row) in enumerate(counts_df.iterrows(), start=1):
        is_total = "Total" in str(row["Cohort"]) or "Combined" in str(row["Cohort"])
        vals = [
            str(row["Cohort"]),
            str(row["Data_Source"]),
            str(row["Histology"]),
            f"{int(row['Primary_Tumor_N']):,}",
            f"{int(row['Solid_Tissue_Normal_N']):,}",
            f"{int(row['GTEx_Normal_Lung_N']):,}",
            f"{int(row['Total_Samples']):,}",
            f"{int(row['Matched_Patient_Pairs']):,}" if int(row["Matched_Patient_Pairs"]) > 0 else "—",
        ]
        for col_idx, v in enumerate(vals):
            cell = tbl_a.rows[r_idx].cells[col_idx]
            cell.width = widths_a[col_idx]
            align = WD_ALIGN_PARAGRAPH.RIGHT if col_idx >= 3 else WD_ALIGN_PARAGRAPH.LEFT
            write_cell_text(cell, v, align=align, bold=is_total, size_pt=10)

    apply_three_line_borders(tbl_a, header_rows=1)

    foot_a = doc.add_paragraph()
    foot_a.paragraph_format.space_before = Pt(3)
    foot_a.paragraph_format.space_after = Pt(12)
    set_run_tnr(
        foot_a.add_run(
            "Note: TCGA barcodes were filtered strictly to Primary Tumor (-01) and Solid Tissue Normal (-11); "
            "2 TCGA-LUAD Recurrent Tumor (-02) samples were excluded. Matched patient pairs share identical 12-character "
            "TCGA patient barcodes (TCGA-XX-XXXX) with both -01 and -11 RNA-seq profiles."
        ),
        size_pt=10.0,
        italic=True,
    )

    # Table B Caption
    cap_b = doc.add_paragraph()
    cap_b.paragraph_format.space_before = Pt(4)
    cap_b.paragraph_format.space_after = Pt(4)
    cap_b.paragraph_format.keep_with_next = True
    set_run_tnr(cap_b.add_run("Table B. "), size_pt=10, bold=True)
    set_run_tnr(
        cap_b.add_run(
            "Sensitivity comparison of the eight hub genes across TCGA vs. GTEx, Combined TCGA-Only, "
            "TCGA-LUAD-Only, TCGA-LUSC-Only, and Matched-Pair Wilcoxon analyses."
        ),
        size_pt=10,
    )

    def idx_by_gene(cid: str) -> pd.DataFrame:
        return comp_df[comp_df["Comparison_ID"] == cid].set_index("Gene")

    ref_df = idx_by_gene("TCGA_vs_GTEx_Reference")
    comb_df = idx_by_gene("TCGA_Only_Combined")
    luad_df = idx_by_gene("TCGA_LUAD_Only")
    lusc_df = idx_by_gene("TCGA_LUSC_Only")
    pair_comb = paired_df[paired_df["Stratum_ID"] == "Combined_TCGA_Lung"].set_index("Gene")

    headers_b = [
        "Gene",
        "Tumor Direction",
        "TCGA vs. GTEx\n(T=1,011; N=288)\nAUC (95% CI)",
        "TCGA vs. GTEx\nBH-FDR",
        "TCGA-Only Combined\n(T=1,011; N=109)\nAUC (95% CI)",
        "TCGA-Only\nBH-FDR",
        "TCGA-LUAD Only\n(T=513; N=59)\nAUC (95% CI)",
        "LUAD\nBH-FDR",
        "TCGA-LUSC Only\n(T=498; N=50)\nAUC (95% CI)",
        "LUSC\nBH-FDR",
        "Matched Pairs (N=108)\nMed Diff | Wilcoxon FDR",
    ]

    tbl_b = doc.add_table(rows=len(GENES) + 1, cols=len(headers_b))
    tbl_b.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_b.autofit = False

    widths_b = [
        Inches(0.64),
        Inches(0.78),
        Inches(1.16),
        Inches(0.66),
        Inches(1.16),
        Inches(0.66),
        Inches(1.16),
        Inches(0.66),
        Inches(1.16),
        Inches(0.66),
        Inches(1.30),
    ]  # Sum = 10.00 inches matching 11.0 - 1.0 margins

    for col_idx, h in enumerate(headers_b):
        cell = tbl_b.rows[0].cells[col_idx]
        cell.width = widths_b[col_idx]
        set_cell_margins(cell, top=55, bottom=55, left=50, right=50)
        align = WD_ALIGN_PARAGRAPH.LEFT if col_idx <= 1 else WD_ALIGN_PARAGRAPH.CENTER
        write_cell_text(cell, h, align=align, bold=True, size_pt=10.0)

    for r_idx, g in enumerate(GENES, start=1):
        dir_short = "Up in tumor" if comb_df.loc[g, "Direction"] == "Upregulated in tumor" else "Down in tumor"
        p_diff = float(pair_comb.loc[g, "Median_Paired_Diff"])
        p_fdr = float(pair_comb.loc[g, "BH_FDR"])
        pair_txt = f"{p_diff:+.2f} | {format_sci_or_dec(p_fdr)}"

        row_vals = [
            g,
            dir_short,
            str(ref_df.loc[g, "AUC_95CI"]),
            format_sci_or_dec(float(ref_df.loc[g, "BH_FDR"])),
            str(comb_df.loc[g, "AUC_95CI"]),
            format_sci_or_dec(float(comb_df.loc[g, "BH_FDR"])),
            str(luad_df.loc[g, "AUC_95CI"]),
            format_sci_or_dec(float(luad_df.loc[g, "BH_FDR"])),
            str(lusc_df.loc[g, "AUC_95CI"]),
            format_sci_or_dec(float(lusc_df.loc[g, "BH_FDR"])),
            pair_txt,
        ]
        for col_idx, val in enumerate(row_vals):
            cell = tbl_b.rows[r_idx].cells[col_idx]
            cell.width = widths_b[col_idx]
            set_cell_margins(cell, top=55, bottom=55, left=50, right=50)
            align = WD_ALIGN_PARAGRAPH.LEFT if col_idx <= 1 else WD_ALIGN_PARAGRAPH.CENTER
            write_cell_text(cell, val, align=align, bold=(col_idx == 0), italic=(col_idx == 0), size_pt=10.0)

    apply_three_line_borders(tbl_b, header_rows=1)

    robust_genes = comb_df[comb_df["ROC_AUC"] >= 0.80].index.tolist()
    n_robust = len(robust_genes)
    comb_min, comb_max = comb_df.loc[robust_genes, "ROC_AUC"].min(), comb_df.loc[robust_genes, "ROC_AUC"].max()
    luad_min, luad_max = luad_df.loc[robust_genes, "ROC_AUC"].min(), luad_df.loc[robust_genes, "ROC_AUC"].max()
    lusc_min, lusc_max = lusc_df.loc[robust_genes, "ROC_AUC"].min(), lusc_df.loc[robust_genes, "ROC_AUC"].max()
    max_robust_fdr = max(
        comb_df.loc[robust_genes, "BH_FDR"].max(),
        luad_df.loc[robust_genes, "BH_FDR"].max(),
        lusc_df.loc[robust_genes, "BH_FDR"].max(),
    )
    plin1_comb_auc = float(comb_df.loc["PLIN1", "ROC_AUC"])
    plin1_luad_auc = float(luad_df.loc["PLIN1", "ROC_AUC"])
    plin1_lusc_auc = float(lusc_df.loc["PLIN1", "ROC_AUC"])
    plin1_pair_comb_fdr = float(pair_comb.loc["PLIN1", "BH_FDR"])
    pair_luad_plin1_fdr = float(
        paired_df[(paired_df["Stratum_ID"] == "TCGA_LUAD") & (paired_df["Gene"] == "PLIN1")]["BH_FDR"].iloc[0]
    )

    foot_b = doc.add_paragraph()
    foot_b.paragraph_format.space_before = Pt(4)
    set_run_tnr(
        foot_b.add_run(
            f"Abbreviations and methods: AUC, tumor-oriented receiver operating characteristic area under the curve "
            f"(scores oriented by biological dysregulation direction so AUC >= 0.50 reflects tumor-normal discrimination); "
            f"95% CI, 1,000 stratified bootstrap resamples (seed = 42); BH-FDR, Benjamini-Hochberg false discovery rate "
            f"adjusted across all 8 hub genes from two-sided Mann-Whitney U tests (group comparisons) or two-sided Wilcoxon "
            f"signed-rank tests (N={int(pair_comb['Matched_Pairs_N'].iloc[0])} within-patient matched pairs, median paired "
            f"difference = Tumor - Solid Tissue Normal). All {len(GENES)}/{len(GENES)} genes preserved identical expression "
            f"direction when GTEx was excluded; {n_robust}/{len(GENES)} genes retained high ROC-AUC "
            f"({comb_min:.3f}-{comb_max:.3f} combined; {luad_min:.3f}-{luad_max:.3f} LUAD; {lusc_min:.3f}-{lusc_max:.3f} LUSC; "
            f"all BH-FDR <= {format_sci_or_dec(max_robust_fdr)}), whereas PLIN1 attenuated in unpaired TCGA-only comparisons "
            f"(AUC = {min(plin1_comb_auc, plin1_luad_auc, plin1_lusc_auc):.3f}-{max(plin1_comb_auc, plin1_luad_auc, plin1_lusc_auc):.3f}) "
            f"while remaining significantly downregulated in combined and LUAD matched-pair analyses "
            f"(FDR = {format_sci_or_dec(plin1_pair_comb_fdr)} and {format_sci_or_dec(pair_luad_plin1_fdr)})."
        ),
        size_pt=10.0,
        italic=True,
    )

    doc.save(out_path)


def plot_roc_figure(df: pd.DataFrame, comp_df: pd.DataFrame, out_stem: Path) -> None:
    """Create 2x4 publication-grade ROC figure overlaying TCGA-GTEx and TCGA-only strata."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    tcga_tum = df[(df["_study"] == "TCGA") & (df["tissue_class"] == "Primary Tumor")]
    tcga_norm = df[(df["_study"] == "TCGA") & (df["tissue_class"] == "Solid Tissue Normal")]
    luad_tum = df[(df["cohort"] == "TCGA-LUAD") & (df["tissue_class"] == "Primary Tumor")]
    luad_norm = df[(df["cohort"] == "TCGA-LUAD") & (df["tissue_class"] == "Solid Tissue Normal")]
    lusc_tum = df[(df["cohort"] == "TCGA-LUSC") & (df["tissue_class"] == "Primary Tumor")]
    lusc_norm = df[(df["cohort"] == "TCGA-LUSC") & (df["tissue_class"] == "Solid Tissue Normal")]
    gtex_norm = df[(df["_study"] == "GTEX") & (df["tissue_class"] == "GTEx Normal Lung")]

    curve_specs = [
        ("TCGA_vs_GTEx_Reference", "TCGA–GTEx", tcga_tum, gtex_norm, "#3B4992", "--", 1.7),
        ("TCGA_Only_Combined", "TCGA-Only Combined", tcga_tum, tcga_norm, "#D62728", "-", 2.1),
        ("TCGA_LUAD_Only", "TCGA-LUAD Only", luad_tum, luad_norm, "#008B45", "-.", 1.6),
        ("TCGA_LUSC_Only", "TCGA-LUSC Only", lusc_tum, lusc_norm, "#E69F00", ":", 2.0),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.8), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    panel_letters = list("ABCDEFGH")

    for idx, gene in enumerate(GENES):
        ax = axes_flat[idx]
        ax.plot([0, 1], [0, 1], color="#B0B0B0", linestyle=":", linewidth=1.0, zorder=1)

        gene_dir = comp_df.loc[
            (comp_df["Comparison_ID"] == "TCGA_Only_Combined") & (comp_df["Gene"] == gene),
            "Direction",
        ].iloc[0]
        dir_tag = "Up in tumor" if gene_dir == "Upregulated in tumor" else "Down in tumor"

        for cid, label, t_df, n_df, color, ls, lw in curve_specs:
            row = comp_df.loc[
                (comp_df["Comparison_ID"] == cid) & (comp_df["Gene"] == gene)
            ].iloc[0]
            sign = 1.0 if row["Direction"] == "Upregulated in tumor" else -1.0
            auc_val = float(row["ROC_AUC"])

            y_true = np.concatenate([np.ones(len(t_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            scores = sign * np.concatenate([t_df[gene].to_numpy(float), n_df[gene].to_numpy(float)])
            fpr, tpr, _ = roc_curve(y_true, scores)

            ax.plot(
                fpr,
                tpr,
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=f"{label}: {auc_val:.3f}",
                zorder=3,
            )

        ax.set_title(
            f"{panel_letters[idx]}. {gene} ({dir_tag})",
            fontsize=11,
            fontweight="bold",
            pad=7,
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="-", linewidth=0.4, color="#E6E6E6", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        leg = ax.legend(
            loc="lower right",
            fontsize=7.6,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.92,
            handlelength=1.8,
            borderpad=0.35,
            labelspacing=0.25,
        )
        leg.set_zorder(5)

        if idx >= 4:
            ax.set_xlabel("1 − Specificity (FPR)", fontsize=10)
        if idx % 4 == 0:
            ax.set_ylabel("Sensitivity (TPR)", fontsize=10)

    fig.suptitle(
        "Sensitivity Analysis of Diagnostic ROC Curves: TCGA-Only (Combined, LUAD, LUSC) vs. TCGA–GTEx Reference",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])

    fig.savefig(f"{out_stem}.png", dpi=600)
    fig.savefig(f"{out_stem}.pdf")
    plt.close(fig)


def plot_boxplot_figure(df: pd.DataFrame, comp_df: pd.DataFrame, out_stem: Path) -> None:
    """Create 2x4 publication-grade expression boxplots across the 5 lung cohorts."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    group_specs = [
        ("TCGA-LUAD Primary Tumor", "LUAD\nTumor\n(n=513)", "#E64B35"),
        ("TCGA-LUAD Adjacent Normal", "LUAD\nNormal\n(n=59)", "#4DBBD5"),
        ("TCGA-LUSC Primary Tumor", "LUSC\nTumor\n(n=498)", "#B03A2E"),
        ("TCGA-LUSC Adjacent Normal", "LUSC\nNormal\n(n=50)", "#3C5488"),
        ("GTEx Normal Lung", "GTEx\nNormal\n(n=288)", "#00A087"),
    ]

    luad_fdr_map = (
        comp_df[comp_df["Comparison_ID"] == "TCGA_LUAD_Only"]
        .set_index("Gene")["BH_FDR"]
        .to_dict()
    )
    lusc_fdr_map = (
        comp_df[comp_df["Comparison_ID"] == "TCGA_LUSC_Only"]
        .set_index("Gene")["BH_FDR"]
        .to_dict()
    )

    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.2), sharex=True)
    axes_flat = axes.ravel()
    panel_letters = list("ABCDEFGH")
    rng = np.random.default_rng(42)

    positions = np.arange(1, len(group_specs) + 1)

    for idx, gene in enumerate(GENES):
        ax = axes_flat[idx]
        data_arrays = [
            df.loc[df["group_label"] == g_label, gene].to_numpy(dtype=float)
            for g_label, _, _ in group_specs
        ]

        bp = ax.boxplot(
            data_arrays,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.6},
            whiskerprops={"color": "#444444", "linewidth": 1.0},
            capprops={"color": "#444444", "linewidth": 1.0},
            boxprops={"linewidth": 1.0, "edgecolor": "#222222"},
        )

        for patch, (_, _, color) in zip(bp["boxes"], group_specs):
            patch.set_facecolor(color)
            patch.set_alpha(0.68)

        # Overlay jittered points (subsampled slightly only if huge? 513 is fine with low alpha)
        for pos, vals, (_, _, color) in zip(positions, data_arrays, group_specs):
            jitter = rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                s=4.5,
                color=color,
                alpha=0.22,
                edgecolors="none",
                zorder=2,
                rasterized=True,
            )

        # Re-draw median lines cleanly on top
        for line in bp["medians"]:
            line.set_zorder(4)

        y_min = min(float(np.min(arr)) for arr in data_arrays)
        y_max = max(float(np.max(arr)) for arr in data_arrays)
        y_span = max(y_max - y_min, 1.0)

        # Significance brackets for LUAD (1 vs 2) and LUSC (3 vs 4)
        bracket_y = y_max + 0.06 * y_span
        bracket_h = 0.03 * y_span
        for x1, x2, fdr_val in [
            (1, 2, float(luad_fdr_map[gene])),
            (3, 4, float(lusc_fdr_map[gene])),
        ]:
            stars = format_sig_stars(fdr_val)
            ax.plot(
                [x1, x1, x2, x2],
                [bracket_y, bracket_y + bracket_h, bracket_y + bracket_h, bracket_y],
                color="#222222",
                linewidth=0.95,
            )
            ax.text(
                (x1 + x2) / 2.0,
                bracket_y + bracket_h + 0.01 * y_span,
                stars,
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold" if stars != "ns" else "normal",
                color="#111111",
            )

        ax.set_ylim(y_min - 0.06 * y_span, y_max + 0.22 * y_span)
        ax.set_title(f"{panel_letters[idx]}. {gene}", fontsize=11.5, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle="-", linewidth=0.4, color="#E5E5E5", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(positions)
        ax.set_xticklabels([short for _, short, _ in group_specs], fontsize=8.3)

        if idx % 4 == 0:
            ax.set_ylabel("Expression [log2(TPM + 0.001)]", fontsize=10)

    fig.suptitle(
        "Hub-Gene Expression Across TCGA-LUAD, TCGA-LUSC (Tumor vs. Adjacent Normal), and GTEx Normal Lung",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Brackets denote Benjamini–Hochberg FDR from two-sided Mann–Whitney U tests (*** FDR < 0.001; ns, not significant, FDR >= 0.05).",
        ha="center",
        fontsize=9.5,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.94])

    fig.savefig(f"{out_stem}.png", dpi=600)
    fig.savefig(f"{out_stem}.pdf")
    plt.close(fig)


def write_manuscript_summary(
    counts_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    t05_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write complete Manuscript_Numbers_Summary.txt with exact metrics and verification checks."""
    lines: List[str] = []
    lines.append("================================================================================")
    lines.append("MANUSCRIPT NUMBERS SUMMARY — REVIEWER MAJOR COMMENT 3 (TCGA-ONLY SENSITIVITY)")
    lines.append("Dataset: UCSC Xena Toil RNA-seq Recompute (TcgaTargetGtex_rsem_gene_tpm)")
    lines.append("Expression Unit: log2(TPM + 0.001) | Bootstrap: 1,000 stratified resamples (seed=42)")
    lines.append("================================================================================\n")

    lines.append("1. EXACT SAMPLE & MATCHED PATIENT PAIR COUNTS")
    lines.append("-" * 80)
    for _, row in counts_df.iterrows():
        lines.append(
            f"- {row['Cohort']} [{row['Data_Source']} | {row['Histology']}]: "
            f"Primary Tumor = {int(row['Primary_Tumor_N'])}, "
            f"Solid Tissue Normal = {int(row['Solid_Tissue_Normal_N'])}, "
            f"GTEx Normal Lung = {int(row['GTEx_Normal_Lung_N'])}, "
            f"Total = {int(row['Total_Samples'])}, "
            f"Matched Patient Pairs = {int(row['Matched_Patient_Pairs'])}"
        )
    lines.append("")

    comp_order = [
        ("TCGA_vs_GTEx_Reference", "2A. REFERENCE COMPARISON: TCGA PRIMARY TUMOR vs. GTEx NORMAL LUNG"),
        ("TCGA_Only_Combined", "2B. PRIMARY SENSITIVITY: COMBINED TCGA-ONLY (PRIMARY TUMOR vs. SOLID TISSUE NORMAL)"),
        ("TCGA_LUAD_Only", "2C. HISTOLOGY-STRATIFIED SENSITIVITY: TCGA-LUAD ONLY"),
        ("TCGA_LUSC_Only", "2D. HISTOLOGY-STRATIFIED SENSITIVITY: TCGA-LUSC ONLY"),
    ]
    for cid, title in comp_order:
        sub = comp_df[comp_df["Comparison_ID"] == cid]
        lines.append(title)
        lines.append("-" * 80)
        for _, r in sub.iterrows():
            lines.append(
                f"  {r['Gene']:<8s} | T_N={int(r['Tumor_N'])}, N_N={int(r['Normal_N'])} | "
                f"T_Med={r['Tumor_Median']:6.3f}, N_Med={r['Normal_Median']:6.3f}, Diff={r['Median_Diff']:+6.3f} "
                f"({r['Direction']}) | AUC={r['AUC_95CI']} | "
                f"Sens={r['Youden_Sensitivity']:.3f}, Spec={r['Youden_Specificity']:.3f} | "
                f"MWU_P={format_sci_or_dec(r['MWU_P_Value'])}, BH_FDR={format_sci_or_dec(r['BH_FDR'])}"
            )
        lines.append("")

    lines.append("3. WITHIN-PATIENT MATCHED-PAIR WILCOXON SIGNED-RANK SENSITIVITY CHECKS")
    lines.append("-" * 80)
    for sid, label in [
        ("Combined_TCGA_Lung", "Combined TCGA Lung Matched Pairs"),
        ("TCGA_LUAD", "TCGA-LUAD Matched Pairs"),
        ("TCGA_LUSC", "TCGA-LUSC Matched Pairs"),
    ]:
        sub = paired_df[paired_df["Stratum_ID"] == sid]
        n_pairs = int(sub["Matched_Pairs_N"].iloc[0])
        lines.append(f"[{label}: N = {n_pairs} pairs]")
        for _, r in sub.iterrows():
            lines.append(
                f"  {r['Gene']:<8s} | Paired_Med_Diff={r['Median_Paired_Diff']:+6.3f} ({r['Direction']}) | "
                f"Concordant={r['Pct_Concordant_Pairs']:.1f}% | "
                f"W={r['Wilcoxon_W']:.1f}, P={format_sci_or_dec(r['Wilcoxon_P_Value'])}, "
                f"BH_FDR={format_sci_or_dec(r['BH_FDR'])}"
            )
        lines.append("")

    lines.append("4. DIRECTION CONSISTENCY & HIGH-AUC RETENTION CHECK (GTEx REMOVED)")
    lines.append("-" * 80)
    n_consistent = int((t05_df["Direction_Consistent_All_Cohorts"] == "Yes").sum())
    lines.append(
        f"- Direction consistency across TCGA-GTEx, Combined TCGA-Only, TCGA-LUAD-Only, and TCGA-LUSC-Only: "
        f"{n_consistent}/{len(t05_df)} genes (100%)"
    )

    for thresh in (0.80, 0.90):
        comb_n = int((t05_df["TCGA_Combined_AUC"] >= thresh).sum())
        luad_n = int((t05_df["TCGA_LUAD_AUC"] >= thresh).sum())
        lusc_n = int((t05_df["TCGA_LUSC_AUC"] >= thresh).sum())
        lines.append(
            f"- Genes with AUC >= {thresh:.2f} without GTEx: "
            f"Combined TCGA-Only = {comb_n}/8 | TCGA-LUAD-Only = {luad_n}/8 | TCGA-LUSC-Only = {lusc_n}/8"
        )

    lines.append("- Gene-level AUC deltas (TCGA-Only Combined minus TCGA-GTEx):")
    for _, r in t05_df.iterrows():
        lines.append(
            f"  {r['Gene']:<8s}: GTEx_AUC={r['TCGA_GTEx_AUC']:.3f} -> "
            f"TCGA_Comb_AUC={r['TCGA_Combined_AUC']:.3f} (Delta={r['Delta_AUC_TCGA_Combined_minus_GTEx']:+.3f}), "
            f"LUAD_AUC={r['TCGA_LUAD_AUC']:.3f}, LUSC_AUC={r['TCGA_LUSC_AUC']:.3f} | "
            f"Direction_Consistent={r['Direction_Consistent_All_Cohorts']}"
        )

    lines.append("")
    lines.append("5. KEY BIOLOGICAL & METHODOLOGICAL TAKEAWAY")
    lines.append("-" * 80)

    robust_mask = t05_df["TCGA_Combined_AUC"] >= 0.80
    robust_genes = t05_df.loc[robust_mask, "Gene"].tolist()
    non_robust_genes = t05_df.loc[~robust_mask, "Gene"].tolist()

    comb_r = t05_df.loc[robust_mask]
    pair_comb_sub = paired_df[paired_df["Stratum_ID"] == "Combined_TCGA_Lung"].set_index("Gene")
    pair_luad_sub = paired_df[paired_df["Stratum_ID"] == "TCGA_LUAD"].set_index("Gene")
    max_tcga_fdr = max(
        comb_r["TCGA_Combined_FDR"].max(),
        comb_r["TCGA_LUAD_FDR"].max(),
        comb_r["TCGA_LUSC_FDR"].max(),
    )
    max_pair_fdr_robust = pair_comb_sub.loc[robust_genes, "BH_FDR"].max()

    up_genes = [g for g in GENES if t05_df.set_index("Gene").loc[g, "Direction_TCGA_Combined"] == "Upregulated in tumor"]
    down_genes = [g for g in GENES if t05_df.set_index("Gene").loc[g, "Direction_TCGA_Combined"] == "Downregulated in tumor"]

    takeaway = (
        f"All {n_consistent}/{len(t05_df)} hub genes preserve identical biological dysregulation direction "
        f"({', '.join(up_genes)} upregulated; {', '.join(down_genes)} downregulated) when GTEx Normal Lung is excluded "
        f"and across both LUAD and LUSC histologies. {len(robust_genes)} of {len(t05_df)} genes ({', '.join(robust_genes)}) "
        f"retain strong diagnostic discrimination (AUC = {comb_r['TCGA_Combined_AUC'].min():.3f}-{comb_r['TCGA_Combined_AUC'].max():.3f} "
        f"combined TCGA-only; {comb_r['TCGA_LUAD_AUC'].min():.3f}-{comb_r['TCGA_LUAD_AUC'].max():.3f} TCGA-LUAD; "
        f"{comb_r['TCGA_LUSC_AUC'].min():.3f}-{comb_r['TCGA_LUSC_AUC'].max():.3f} TCGA-LUSC; all BH-FDR <= {format_sci_or_dec(max_tcga_fdr)}) "
        f"and highly significant within-patient matched-pair differences (combined N={int(pair_comb_sub['Matched_Pairs_N'].iloc[0])}, "
        f"all Wilcoxon BH-FDR <= {format_sci_or_dec(max_pair_fdr_robust)}), demonstrating that external validation is not driven "
        f"by TCGA vs. GTEx batch/source confounding."
    )
    if non_robust_genes:
        ref_idx = comp_df[comp_df["Comparison_ID"] == "TCGA_vs_GTEx_Reference"].set_index("Gene")
        comb_idx = comp_df[comp_df["Comparison_ID"] == "TCGA_Only_Combined"].set_index("Gene")
        luad_idx = comp_df[comp_df["Comparison_ID"] == "TCGA_LUAD_Only"].set_index("Gene")
        lusc_idx = comp_df[comp_df["Comparison_ID"] == "TCGA_LUSC_Only"].set_index("Gene")
        for ng in non_robust_genes:
            takeaway += (
                f" Notably, {ng} attenuates in unpaired TCGA-only AUC "
                f"({comb_idx.loc[ng, 'ROC_AUC']:.3f} combined, {luad_idx.loc[ng, 'ROC_AUC']:.3f} LUAD, "
                f"{lusc_idx.loc[ng, 'ROC_AUC']:.3f} LUSC vs. {ref_idx.loc[ng, 'ROC_AUC']:.3f} with GTEx) "
                f"due to lower baseline expression in TCGA adjacent normal lung ({comb_idx.loc[ng, 'Normal_Median']:.3f} "
                f"vs. {ref_idx.loc[ng, 'Normal_Median']:.3f} in GTEx), yet remains significantly downregulated in within-patient "
                f"matched pairs for Combined TCGA (N={int(pair_comb_sub['Matched_Pairs_N'].iloc[0])}, "
                f"FDR={format_sci_or_dec(pair_comb_sub.loc[ng, 'BH_FDR'])}) and TCGA-LUAD "
                f"(N={int(pair_luad_sub['Matched_Pairs_N'].iloc[0])}, FDR={format_sci_or_dec(pair_luad_sub.loc[ng, 'BH_FDR'])})."
            )
    lines.append(takeaway)
    lines.append("================================================================================")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(LOGS_DIR / "03_generate_tables_and_figures.log")

    df = pd.read_csv(DATA_DIR / "TCGA_GTEx_Lung_8HubGenes_Full.tsv", sep="\t")
    counts_df = pd.read_csv(DATA_DIR / "sample_counts_breakdown.csv")
    comp_df = pd.read_csv(DATA_DIR / "sensitivity_all_comparisons.csv")
    paired_df = pd.read_csv(DATA_DIR / "sensitivity_matched_pairs.csv")

    logger.info("Loaded data and sensitivity results cleanly.")

    sheets = build_csv_tables(counts_df, comp_df, paired_df)
    logger.info("Generated 5 CSV tables in %s", TABLES_DIR)

    xlsx_path = TABLES_DIR / "Supplementary_Table_TCGA_Sensitivity.xlsx"
    export_formatted_excel(sheets, xlsx_path)
    logger.info("Generated formatted Excel workbook: %s", xlsx_path)

    docx_path = TABLES_DIR / "Supplementary_Table_TCGA_Sensitivity_Publication_Ready.docx"
    export_publication_docx(counts_df, comp_df, paired_df, docx_path)
    logger.info("Generated publication-ready Word document: %s", docx_path)

    roc_stem = FIGURES_DIR / "Figure_S_TCGA_Only_ROC_2x4_600dpi"
    plot_roc_figure(df, comp_df, roc_stem)
    logger.info("Generated ROC figure (PNG 600 DPI + PDF): %s", roc_stem)

    box_stem = FIGURES_DIR / "Figure_S_TCGA_Only_Boxplots_2x4_600dpi"
    plot_boxplot_figure(df, comp_df, box_stem)
    logger.info("Generated Boxplot figure (PNG 600 DPI + PDF): %s", box_stem)

    summary_path = TABLES_DIR / "Manuscript_Numbers_Summary.txt"
    write_manuscript_summary(counts_df, comp_df, paired_df, sheets["05_AUC_Comparison"], summary_path)
    logger.info("Generated summary file: %s", summary_path)


if __name__ == "__main__":
    main()
