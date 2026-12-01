#!/usr/bin/env Rscript
# 05_Quality_Control.R
# Comprehensive automated quality-control audit verifying:
#   1. Gene list integrity & 13/13 mapping
#   2. Statistical & mathematical consistency across all CSV result tables
#   3. Exact match between plotted values and result tables
#   4. Presence & non-zero file sizes of all 8 required figure deliverables

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
})

get_project_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1])))
    if (basename(script_dir) == "04_functional_enrichment") return(dirname(script_dir))
    return(script_dir)
  }
  cwd <- getwd()
  if (basename(cwd) == "04_functional_enrichment") return(dirname(cwd))
  return(cwd)
}

base_dir <- get_project_root()
res_dir <- file.path(base_dir, "results", "functional_enrichment")
fig_dir <- file.path(base_dir, "figures", "functional_enrichment")
log_dir <- file.path(base_dir, "logs", "functional_enrichment")
log_file <- file.path(log_dir, "Execution_Log.txt")
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

log_msg <- function(msg) {
  cat(sprintf("[%s] [QC] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), msg),
      file = log_file, append = TRUE)
  cat(msg, "\n")
}

parse_ratio <- function(x) {
  sapply(strsplit(as.character(x), "/", fixed = TRUE), function(p) as.numeric(p[1]) / as.numeric(p[2]))
}

log_msg("Starting automated Quality Control verification...")

# 1. Input & Gene Mapping QC
input_genes <- trimws(readLines(file.path(base_dir, "data", "enrichment", "Input_13_Genes.txt"), warn = FALSE))
input_genes <- input_genes[nzchar(input_genes)]
stopifnot(length(input_genes) == 13, length(unique(input_genes)) == 13)

map_df <- read_csv(file.path(res_dir, "Gene_Mapping_Report.csv"), show_col_types = FALSE)
stopifnot(
  nrow(map_df) == 13,
  all(input_genes == map_df$Original_Gene),
  all(grepl("^Mapped", map_df$Mapping_Status)),
  !any(is.na(map_df$Entrez_ID)),
  !any(is.na(map_df$Ensembl_ID))
)
log_msg("PASS: 13/13 input genes verified and mapped with valid Entrez & Ensembl IDs.")

# 2. Enrichment CSV Tables QC
req_cols <- c(
  "Term_ID", "Term_Name", "Category", "P_Value", "Adjusted_P_Value", "FDR",
  "Gene_Count", "Gene_Ratio", "Background_Ratio", "Fold_Enrichment",
  "Associated_Genes", "Database", "Statistical_Method"
)

csv_files <- c("GO_BP_Results.csv", "GO_CC_Results.csv", "GO_MF_Results.csv", "KEGG_Results.csv")
total_rows <- 0
for (fn in csv_files) {
  p <- file.path(res_dir, fn)
  stopifnot(file.exists(p))
  df <- read_csv(p, show_col_types = FALSE)
  stopifnot(all(req_cols %in% names(df)), nrow(df) > 0)

  recalc_fe <- parse_ratio(df$Gene_Ratio) / parse_ratio(df$Background_Ratio)
  max_fe_err <- max(abs(df$Fold_Enrichment - recalc_fe))
  stopifnot(
    max_fe_err < 1e-8,
    all(df$P_Value >= 0 & df$P_Value <= 1),
    all(df$FDR >= 0 & df$FDR <= 1),
    all(df$FDR + 1e-12 >= df$P_Value),
    all(df$Adjusted_P_Value == df$FDR),
    all(df$Gene_Count >= 1)
  )
  total_rows <- total_rows + nrow(df)
  log_msg(sprintf("PASS: %s | rows=%d | sig(FDR<0.05)=%d | nominal(P<0.05)=%d | max_FE_err=%.2e",
                  fn, nrow(df), sum(df$FDR < 0.05), sum(df$P_Value < 0.05), max_fe_err))
}

all_df <- read_csv(file.path(res_dir, "Functional_Enrichment_All_Results.csv"), show_col_types = FALSE)
stopifnot(nrow(all_df) == total_rows)
log_msg(sprintf("PASS: Functional_Enrichment_All_Results.csv row count matches sum (%d).", total_rows))

# 3. Plotted Terms Exact Reconciliation
plotted <- read_csv(file.path(res_dir, "Raw_Web_Platform_Results", "Plotted_Terms_Verification.csv"), show_col_types = FALSE)
joined <- plotted %>%
  left_join(all_df %>% select(Term_ID, Category, P_Value_tbl = P_Value, FDR_tbl = FDR,
                              Gene_Count_tbl = Gene_Count, FE_tbl = Fold_Enrichment),
            by = c("Term_ID", "Category"))
stopifnot(
  nrow(joined) == nrow(plotted),
  !any(is.na(joined$FE_tbl)),
  max(abs(joined$Fold_Enrichment - joined$FE_tbl)) < 1e-9,
  max(abs(joined$FDR - joined$FDR_tbl)) < 1e-12,
  all(joined$Gene_Count == joined$Gene_Count_tbl)
)
log_msg(sprintf("PASS: All %d plotted terms match source CSV tables identically.", nrow(plotted)))

# 4. Figure Deliverables QC
req_figs <- c(
  "Functional_Enrichment_13_Genes_Composite.png",
  "Functional_Enrichment_13_Genes_Composite_600dpi.png",
  "Functional_Enrichment_13_Genes_Composite.pdf",
  "Functional_Enrichment_13_Genes_Composite.svg",
  "GO_BP_Enrichment.png",
  "GO_CC_Enrichment.png",
  "GO_MF_Enrichment.png",
  "KEGG_Enrichment.png"
)

for (fg in req_figs) {
  fp <- file.path(fig_dir, fg)
  stopifnot(file.exists(fp), file.info(fp)$size > 10000)
  log_msg(sprintf("PASS: Figure %s (%.1f KB)", fg, file.info(fp)$size / 1024))
}

log_msg("ALL QUALITY CONTROL CHECKS PASSED.")
