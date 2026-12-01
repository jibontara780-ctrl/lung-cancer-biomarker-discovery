# Lung Cancer Biomarker Discovery Pipeline

Reproducible end-to-end bioinformatics and machine learning pipeline for multi-cohort lung cancer transcriptomic analysis, **Super Hybrid Stacking (SHS)** classification, consensus biomarker identification, functional enrichment, external TCGA–GTEx validation, missense variant filtering, and drug repurposing prioritization.

---

## Repository Structure

```text
lung-cancer-biomarker-discovery/
├── 01_deg_and_preprocessing/
│   ├── 01_deg_filtering_volcano_and_venn.py     # 4-cohort DEG filtering (adj.P.Val < 0.05, |logFC| >= 1.75), Volcano plots & 4-way Venn
│   ├── 02_geo_data_preprocessing.ipynb          # GEO TXT-to-CSV conversion, probe annotation merge, filtering, transpose & binary labeling
│   └── 03_combat_batch_correction.ipynb         # ComBat batch correction, RobustScaler preprocessing, Figures 4 & 5
├── 02_ml_and_biomarker_discovery/
│   ├── 01_unified_ml_pipeline.py                # Leakage-free repeated patient-grouped CV, LOCO validation & SHS modeling
│   ├── 02_ml_common_genes_intersection.py       # 3-way intersection of top 2,000 genes (Boruta ∩ SVM-RFE ∩ LIME) & Venn plot
│   └── 03_final_biomarker_signature.py          # Intersection of ML consensus genes with 4-dataset common DEGs & Venn plot
├── 03_model_interpretation_and_correlation/
│   ├── 01_generate_figures_6_7_9.py             # Figures 6, 7, and 9 (600 DPI PNG/PDF + metric CSVs)
│   ├── 02_figure_10_lime_interpretation.py      # Figure 10: LIME local explanation of SHS on the final 13-gene signature
│   ├── 03_figure_11_spearman_correlation.py     # Figure 11: 13×13 Spearman correlation heatmap & matrix across all samples
│   └── 04_figure_s3_within_class_spearman.py    # Figure S3: Within-Tumor vs. Within-Normal Spearman heatmaps & BH-FDR stats
├── 04_functional_enrichment/
│   ├── 00_web_enrichment_and_mapping.py         # Gene verification (MyGene.info/HGNC, NCBI, Ensembl) & g:Profiler/Enrichr/PANTHER queries
│   ├── 01_gene_mapping.R                        # Bioconductor org.Hs.eg.db gene mapping & cross-validation
│   ├── 02_go_enrichment.R                       # GO (BP, CC, MF) Over-Representation Analysis (clusterProfiler)
│   ├── 03_kegg_enrichment.R                     # KEGG Pathway Over-Representation Analysis (clusterProfiler + KEGGREST)
│   ├── 04_enrichment_visualization.R            # ShinyGO-style horizontal lollipop plots & 2×2 composite figure (PNG/PDF/SVG)
│   ├── 05_quality_control.R                     # Automated statistical & deliverable QC verification
│   └── run_enrichment_pipeline.sh               # Master script running Steps 0–5
├── 05_tcga_gtex_validation/
│   ├── 01_tcga_gtex_hub_gene_validation.py      # External TCGA vs. GTEx validation of the 8 PPI hub genes (MWU, FDR, ROC, Boxplots)
│   └── sensitivity_analysis/
│       ├── 01_download_tcga_xena.py             # Downloads matched TCGA-LUAD, TCGA-LUSC & GTEx Normal Lung from UCSC Xena Toil hub
│       ├── 02_run_sensitivity_analysis.py       # TCGA-only, LUAD/LUSC stratified, reference & matched-pair Wilcoxon sensitivity tests
│       └── 03_generate_tables_and_figures.py    # Supplementary CSV, Excel, Word (.docx) tables, 600 DPI figures & summary report
├── 06_variant_and_drug_prioritization/
│   ├── 01_high_risk_nssnp_filtering.py          # Ensembl BioMart missense nsSNP filtering (SIFT, PolyPhen-2, ClinVar)
│   └── 02_dsigdb_compound_prioritization.py     # DSigDB compound prioritization for molecular docking across the 8 hub genes
├── data/
│   ├── deg_raw/                                 # Raw *_deg.txt inputs for Stage 1
│   ├── series_matrix/                           # Optional GEO *_series_matrix.txt files for Patient_ID extraction
│   ├── enrichment/Input_13_Genes.txt            # Final 13 consensus biomarker symbols for functional enrichment
│   ├── tcga_gtex/                               # UCSC Xena TSV input for Stage 5 primary validation
│   ├── variants/                                # Ensembl BioMart TSV input for Stage 6 nsSNP filtering
│   └── drug_repurposing/                        # Enrichr DSigDB export table for Stage 6 compound prioritization
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Pipeline Overview

1. **Differential Expression & Preprocessing (`01_deg_and_preprocessing/`)**
   - **`01_deg_filtering_volcano_and_venn.py`**: Filters DEGs (`adj.P.Val < 0.05` and `|logFC| >= 1.75`) across four NCBI GEO lung cancer datasets (`GSE18842`, `GSE19804`, `GSE151101`, `GSE31210`), outputs up/downregulated gene lists, pairwise/3-way/4-way overlaps (`Common_DEGs_4_Datasets.csv`), per-dataset Volcano plots, and a 4-way Venn diagram.
   - **`02_geo_data_preprocessing.ipynb`**: Converts GEO `.txt` tables to `.csv`, merges probe annotations (`adj.P.Val`, `P.Value`, `Gene.symbol`), filters probes, transposes matrices, and assigns binary `target` labels (`0` = Normal, `1` = Cancer).
   - **`03_combat_batch_correction.ipynb`**: Merges `GSE18842`, `GSE19804`, and `GSE151101` (448 samples: 218 Normal, 230 Cancer), applies ComBat batch-effect correction (`scanpy.pp.combat`), checks missing/infinite/zero-variance features, applies `RobustScaler` (without clipping), and generates **Figure 4** (PCA before/after ComBat) and **Figure 5** (boxplots before/after ComBat + RobustScaler).

2. **Leakage-Free Machine Learning & Consensus Biomarker Discovery (`02_ml_and_biomarker_discovery/`)**
   - **`01_unified_ml_pipeline.py`**: Repeated patient-grouped 5-fold CV (`3 repeats × 5 folds = 15 folds` via `StratifiedGroupKFold` using GEO `Patient_ID`, falling back to `StratifiedKFold`) plus **Leave-One-Cohort-Out (LOCO)** validation. Performs inside-fold median imputation, zero-variance filtering, `RobustScaler`, and three feature rankers (**Boruta**, **SVM-RFE**, **LIME**) across 8 subset sizes (`8000` down to `1000` genes; primary = `2000`). Evaluates **Extra Trees**, **XGBoost**, **Soft Voting** (`RF + ET + XGB`), **Stacking** (`LDA + ET + XGB` → `LogisticRegression`), **Super Hybrid Stacking (SHS)** (`RF + ET + XGB + SVM + LDA` → `LogisticRegression`), **Regularized Logistic Regression** baseline, leave-one-learner-out **SHS ablations**, and paired t-tests.
   - **`02_ml_common_genes_intersection.py`**: Computes the 3-way overlap among top 2,000 genes from Boruta, SVM-RFE, and LIME (`Boruta ∩ SVM-RFE ∩ LIME`, 133 ML consensus genes) and plots a 3-way Venn diagram.
   - **`03_final_biomarker_signature.py`**: Intersects the ML consensus gene set with `Common_DEGs_4_Datasets.csv` to derive the final **13-gene biomarker signature** (`ABCA8`, `ACADL`, `ADAMTS8`, `ADH1B`, `BTNL9`, `CA4`, `CFD`, `CLDN18`, `CLIC5`, `COL10A1`, `FABP4`, `GOLM1`, `HHIP`).

3. **Model Explainability & Correlation Analysis (`03_model_interpretation_and_correlation/`)**
   - **`01_generate_figures_6_7_9.py`**: Generates **Figure 6** (SHS meta-learner base-learner coefficients), **Figure 7** (2×3 OOF confusion matrices & ROC curves for Boruta, SVM-RFE, and LIME), and **Figure 9** (5-fold patient-grouped CV evaluation of SHS on the 13-gene signature).
   - **`02_figure_10_lime_interpretation.py`**: Generates **Figure 10** (LIME local explanation with `5,000` perturbations for a held-out Cancer sample predicted near `0.97` probability across all 13 signature genes).
   - **`03_figure_11_spearman_correlation.py`**: Generates **Figure 11** (13×13 Spearman rank correlation matrix and heatmap across all 448 samples).
   - **`04_figure_s3_within_class_spearman.py`**: Generates **Supplementary Figure S3** (stratified Within-Tumor `n=230` vs. Within-Normal `n=218` 13×13 Spearman heatmaps and Benjamini–Hochberg FDR pairwise statistics).

4. **Functional Enrichment Analysis (`04_functional_enrichment/`)**
   - Validates all 13 genes against Bioconductor `org.Hs.eg.db`, MyGene.info/HGNC, NCBI Gene, and Ensembl REST; runs GO (`BP`, `CC`, `MF`) and KEGG pathway Over-Representation Analysis (`clusterProfiler` + `KEGGREST`) with cross-platform queries (`g:Profiler`, `Enrichr`, `PANTHER`); generates publication lollipop plots (`PNG`/`PDF`/`SVG`) and runs automated QC checks.

5. **External TCGA–GTEx Validation & Sensitivity Analyses (`05_tcga_gtex_validation/`)**
   - Evaluates the 8 PPI-derived hub genes (`ACADL`, `FABP4`, `BTNL9`, `COL10A1`, `ADH1B`, `CFD`, `PLIN1`, `PLIN2`) using UCSC Xena Toil RNA-seq data:
   - **`01_tcga_gtex_hub_gene_validation.py`**: Primary TCGA vs. GTEx comparison (Robust scaling, Mann–Whitney U, BH-FDR, ROC-AUC, Youden index, 2×4 ROC/Boxplot figures, formatted Excel workbook).
   - **`sensitivity_analysis/`**: Downloads matched TCGA-LUAD, TCGA-LUSC (`-01` tumor, `-11` solid tissue normal), and GTEx Normal Lung cohorts; computes TCGA-only combined, LUAD/LUSC histology-stratified, reference TCGA-vs-GTEx, and within-patient matched-pair Wilcoxon tests with 1,000-bootstrap 95% CIs; exports CSV, `.xlsx`, `.docx`, 600 DPI figures, and summary text.

6. **Variant & Drug Repurposing Prioritization (`06_variant_and_drug_prioritization/`)**
   - **`01_high_risk_nssnp_filtering.py`**: Filters Ensembl BioMart variants (`mart_export (1).txt`) for deleterious missense nsSNPs (`SIFT <= 0.05` & deleterious, `PolyPhen-2` probably/possibly damaging, ClinVar pathogenic/likely pathogenic/benign, `missense_variant`), converts 1-letter to 3-letter amino acid substitutions, and saves CSV/XLSX.
   - **`02_dsigdb_compound_prioritization.py`**: Filters significant DSigDB terms (`Adjusted P-value < 0.05`) overlapping the 8 hub genes, canonicalizes compound names across CMap/TTD/CTD entries, ranks candidates via weighted percentiles (40% Adj. P-value, 30% Combined Score, 25% hub overlap, 5% Odds Ratio), and exports Top-10 docking candidates (CSV & formatted Excel).

---

## Setup & Dependencies

### Python Environment (Python 3.10+ recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### R / Bioconductor Environment (for `04_functional_enrichment/`)

Install CRAN and Bioconductor packages used by `01_gene_mapping.R` – `05_quality_control.R`:

```r
install.packages(c(
  "BiocManager", "dplyr", "readr", "tidyr",
  "jsonlite", "ggplot2", "patchwork", "cowplot", "svglite"
))
BiocManager::install(c(
  "AnnotationDbi", "org.Hs.eg.db", "GO.db", "clusterProfiler", "KEGGREST"
))
```

---

## Input Data Placement

Raw datasets and generated outputs are excluded from Git tracking. Place required input files into `data/` before running the corresponding stage:

- **Stage 1 (`01_deg_and_preprocessing/`)**:
  - `data/deg_raw/` — `GSE18842_deg.txt`, `GSE19804_deg.txt`, `GSE151101_deg.txt`, `GSE31210_deg.txt`
  - `data/` — `GSE18842_matrix_Transpose_labeled.csv`, `GSE19804_matrix_Transpose_labeled.csv`, `GSE151101_matrix_Transpose_labeled.csv` (or generate via `02_geo_data_preprocessing.ipynb`)
- **Stage 2 & 3 (`02_ml_and_biomarker_discovery/`, `03_model_interpretation_and_correlation/`)**:
  - `data/combined_combat_preprocessed.csv` (generated by `03_combat_batch_correction.ipynb`)
  - `data/series_matrix/` *(optional)* — GEO `GSE*_series_matrix.txt` files for `Patient_ID` grouping
  - `results/deg_analysis/Common_DEGs_4_Datasets.csv` (generated by `01_deg_filtering_volcano_and_venn.py`, or place directly in `data/Common_DEGs_4_Datasets.csv`)
- **Stage 4 (`04_functional_enrichment/`)**:
  - `data/enrichment/Input_13_Genes.txt` (included in repository)
- **Stage 5 (`05_tcga_gtex_validation/`)**:
  - `data/tcga_gtex/denseDataOnlyDownload (1).tsv` (for `01_tcga_gtex_hub_gene_validation.py`; `sensitivity_analysis/01_download_tcga_xena.py` downloads directly from UCSC Xena)
- **Stage 6 (`06_variant_and_drug_prioritization/`)**:
  - `data/variants/mart_export (1).txt` (for `01_high_risk_nssnp_filtering.py`)
  - `data/drug_repurposing/DSigDB_table.txt` (for `02_dsigdb_compound_prioritization.py`)

---

## Running the Pipeline

Run commands from the repository root (`results/`, `figures/`, and `logs/` are created automatically):

```bash
# Stage 1: DEG filtering, Volcano plots, Venn diagram & ComBat preprocessing
python3 01_deg_and_preprocessing/01_deg_filtering_volcano_and_venn.py
jupyter notebook 01_deg_and_preprocessing/02_geo_data_preprocessing.ipynb
jupyter notebook 01_deg_and_preprocessing/03_combat_batch_correction.ipynb

# Stage 2: Leakage-free ML pipeline & consensus biomarker identification
python3 02_ml_and_biomarker_discovery/01_unified_ml_pipeline.py
python3 02_ml_and_biomarker_discovery/02_ml_common_genes_intersection.py
python3 02_ml_and_biomarker_discovery/03_final_biomarker_signature.py

# Stage 3: Model explainability & correlation figures
python3 03_model_interpretation_and_correlation/01_generate_figures_6_7_9.py
python3 03_model_interpretation_and_correlation/02_figure_10_lime_interpretation.py
python3 03_model_interpretation_and_correlation/03_figure_11_spearman_correlation.py
python3 03_model_interpretation_and_correlation/04_figure_s3_within_class_spearman.py

# Stage 4: Functional enrichment analysis (Python + R)
bash 04_functional_enrichment/run_enrichment_pipeline.sh

# Stage 5: External TCGA-GTEx validation & sensitivity analysis
python3 05_tcga_gtex_validation/01_tcga_gtex_hub_gene_validation.py
python3 05_tcga_gtex_validation/sensitivity_analysis/01_download_tcga_xena.py
python3 05_tcga_gtex_validation/sensitivity_analysis/02_run_sensitivity_analysis.py
python3 05_tcga_gtex_validation/sensitivity_analysis/03_generate_tables_and_figures.py

# Stage 6: Missense variant filtering & DSigDB compound prioritization
python3 06_variant_and_drug_prioritization/01_high_risk_nssnp_filtering.py
python3 06_variant_and_drug_prioritization/02_dsigdb_compound_prioritization.py
```
