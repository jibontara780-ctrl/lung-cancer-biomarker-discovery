#!/usr/bin/env Rscript
# 02_GO_Enrichment.R
# Perform Gene Ontology (BP, CC, MF) Over-Representation Analysis (ORA)
# for the 13 validated Homo sapiens genes using clusterProfiler + org.Hs.eg.db.

suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(GO.db)
  library(AnnotationDbi)
  library(dplyr)
  library(readr)
  library(tidyr)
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
map_csv <- file.path(res_dir, "Gene_Mapping_Report.csv")
raw_dir <- file.path(res_dir, "Raw_Web_Platform_Results")
log_dir <- file.path(base_dir, "logs", "functional_enrichment")
log_file <- file.path(log_dir, "Execution_Log.txt")
dir.create(raw_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

mapping_df <- read_csv(map_csv, show_col_types = FALSE)
stopifnot(nrow(mapping_df) == 13)
entrez_ids <- unique(as.character(mapping_df$Entrez_ID))
stopifnot(length(entrez_ids) == 13, !any(is.na(entrez_ids)))

log_msg <- function(msg) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), msg),
      file = log_file, append = TRUE)
  cat(msg, "\n")
}

parse_ratio_num <- function(x) {
  parts <- strsplit(as.character(x), "/", fixed = TRUE)
  sapply(parts, function(p) as.numeric(p[1]) / as.numeric(p[2]))
}

parse_ratio_denom <- function(x) {
  parts <- strsplit(as.character(x), "/", fixed = TRUE)
  sapply(parts, function(p) as.integer(p[2]))
}

format_go_results <- function(ego_obj, ont_code, category_label, db_version, stat_method) {
  if (is.null(ego_obj) || nrow(as.data.frame(ego_obj)) == 0) {
    return(tibble(
      Term_ID = character(),
      Term_Name = character(),
      Category = character(),
      P_Value = numeric(),
      Adjusted_P_Value = numeric(),
      FDR = numeric(),
      Gene_Count = integer(),
      Gene_Ratio = character(),
      Background_Ratio = character(),
      Fold_Enrichment = numeric(),
      Associated_Genes = character(),
      Input_Gene_Count = integer(),
      Background_Gene_Count = integer(),
      Neg_Log10_FDR = numeric(),
      Significance_Status = character(),
      Database = character(),
      Statistical_Method = character()
    ))
  }
  df <- as.data.frame(ego_obj)
  gene_ratio_val <- parse_ratio_num(df$GeneRatio)
  bg_ratio_val <- parse_ratio_num(df$BgRatio)
  fold_enr <- gene_ratio_val / bg_ratio_val
  input_n <- parse_ratio_denom(df$GeneRatio)
  bg_n <- parse_ratio_denom(df$BgRatio)

  tibble(
    Term_ID = as.character(df$ID),
    Term_Name = as.character(df$Description),
    Category = category_label,
    P_Value = as.numeric(df$pvalue),
    Adjusted_P_Value = as.numeric(df$p.adjust),
    FDR = as.numeric(df$p.adjust),
    Gene_Count = as.integer(df$Count),
    Gene_Ratio = as.character(df$GeneRatio),
    Background_Ratio = as.character(df$BgRatio),
    Fold_Enrichment = as.numeric(fold_enr),
    Associated_Genes = gsub("/", "; ", as.character(df$geneID), fixed = TRUE),
    Input_Gene_Count = as.integer(input_n),
    Background_Gene_Count = as.integer(bg_n),
    Neg_Log10_FDR = -log10(pmax(as.numeric(df$p.adjust), .Machine$double.xmin)),
    Significance_Status = ifelse(as.numeric(df$p.adjust) < 0.05,
                                 "Significant (FDR < 0.05)",
                                 "Exploratory (FDR >= 0.05)"),
    Database = paste0("GO (", ont_code, ") via org.Hs.eg.db v", db_version, " / GO.db v", packageVersion("GO.db")),
    Statistical_Method = stat_method
  ) %>%
    arrange(FDR, P_Value, desc(Fold_Enrichment))
}

org_ver <- as.character(packageVersion("org.Hs.eg.db"))
cp_ver <- as.character(packageVersion("clusterProfiler"))

ontologies <- list(
  BP = list(ont = "BP", label = "GO Biological Process (BP)", out = "GO_BP_Results.csv"),
  CC = list(ont = "CC", label = "GO Cellular Component (CC)", out = "GO_CC_Results.csv"),
  MF = list(ont = "MF", label = "GO Molecular Function (MF)", out = "GO_MF_Results.csv")
)

for (key in names(ontologies)) {
  spec <- ontologies[[key]]
  log_msg(sprintf("Running enrichGO (%s) with clusterProfiler v%s, org.Hs.eg.db v%s (BH FDR, minGSSize=10, maxGSSize=500, full table export)",
                  spec$ont, cp_ver, org_ver))

  # Standard clusterProfiler parameters (minGSSize = 10, maxGSSize = 500), exporting all tested terms (pvalueCutoff = 1, qvalueCutoff = 1)
  ego_std <- enrichGO(
    gene          = entrez_ids,
    OrgDb         = org.Hs.eg.db,
    keyType       = "ENTREZID",
    ont           = spec$ont,
    pAdjustMethod = "BH",
    pvalueCutoff  = 1.0,
    qvalueCutoff  = 1.0,
    minGSSize     = 10,
    maxGSSize     = 500,
    readable      = TRUE
  )

  res_std <- format_go_results(
    ego_std,
    spec$ont,
    spec$label,
    org_ver,
    "ORA (Hypergeometric test, Benjamini-Hochberg FDR; minGSSize=10, maxGSSize=500)"
  )
  write_csv(res_std, file.path(res_dir, spec$out))

  # Also run sensitivity check with minGSSize=2, maxGSSize=5000 (matching ShinyGO size filter)
  ego_min2 <- enrichGO(
    gene          = entrez_ids,
    OrgDb         = org.Hs.eg.db,
    keyType       = "ENTREZID",
    ont           = spec$ont,
    pAdjustMethod = "BH",
    pvalueCutoff  = 1.0,
    qvalueCutoff  = 1.0,
    minGSSize     = 2,
    maxGSSize     = 5000,
    readable      = TRUE
  )
  res_min2 <- format_go_results(
    ego_min2,
    spec$ont,
    spec$label,
    org_ver,
    "ORA (Hypergeometric test, Benjamini-Hochberg FDR; minGSSize=2, maxGSSize=5000)"
  )
  write_csv(res_min2, file.path(raw_dir, paste0("clusterProfiler_", key, "_minGS2_maxGS5000.csv")))

  sig_std <- sum(res_std$FDR < 0.05)
  sig_min2 <- sum(res_min2$FDR < 0.05)
  log_msg(sprintf("  GO %s: total tested (minGS=10)=%d, FDR<0.05=%d | (minGS=2)=%d, FDR<0.05=%d",
                  spec$ont, nrow(res_std), sig_std, nrow(res_min2), sig_min2))
}
