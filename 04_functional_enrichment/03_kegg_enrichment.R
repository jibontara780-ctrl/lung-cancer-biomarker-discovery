#!/usr/bin/env Rscript
# 03_KEGG_Enrichment.R
# Perform KEGG Pathway Over-Representation Analysis (ORA) for Homo sapiens (hsa)
# using clusterProfiler::enrichKEGG (live KEGG REST API) and KEGGREST.

suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(KEGGREST)
  library(AnnotationDbi)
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
map_csv <- file.path(res_dir, "Gene_Mapping_Report.csv")
raw_dir <- file.path(res_dir, "Raw_Web_Platform_Results")
log_dir <- file.path(base_dir, "logs", "functional_enrichment")
log_file <- file.path(log_dir, "Execution_Log.txt")
db_log_file <- file.path(log_dir, "Database_Log.txt")
dir.create(raw_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

mapping_df <- read_csv(map_csv, show_col_types = FALSE)
stopifnot(nrow(mapping_df) == 13)
entrez_ids <- unique(as.character(mapping_df$Entrez_ID))

log_msg <- function(msg) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), msg),
      file = log_file, append = TRUE)
  cat(msg, "\n")
}

# Record live KEGG release info
kegg_info <- tryCatch(paste(keggInfo("kegg"), collapse = " | "), error = function(e) as.character(e))
kegg_hsa_info <- tryCatch(paste(keggInfo("hsa"), collapse = " | "), error = function(e) as.character(e))
cat(sprintf("[%s] KEGG Release Info:\n%s\n%s\n",
            format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), kegg_info, kegg_hsa_info),
    file = db_log_file, append = TRUE)

log_msg("Running clusterProfiler::enrichKEGG (organism='hsa', BH FDR, live KEGG REST API)")

ekegg <- enrichKEGG(
  gene          = entrez_ids,
  organism      = "hsa",
  keyType       = "kegg",
  pvalueCutoff  = 1.0,
  pAdjustMethod = "BH",
  minGSSize     = 10,
  maxGSSize     = 500,
  qvalueCutoff  = 1.0,
  use_internal_data = FALSE
)

ekegg_readable <- setReadable(ekegg, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")

parse_ratio_num <- function(x) {
  parts <- strsplit(as.character(x), "/", fixed = TRUE)
  sapply(parts, function(p) as.numeric(p[1]) / as.numeric(p[2]))
}
parse_ratio_denom <- function(x) {
  parts <- strsplit(as.character(x), "/", fixed = TRUE)
  sapply(parts, function(p) as.integer(p[2]))
}

format_kegg <- function(kobj, stat_desc) {
  if (is.null(kobj) || nrow(as.data.frame(kobj)) == 0) {
    return(tibble())
  }
  df <- as.data.frame(kobj)
  gene_ratio_val <- parse_ratio_num(df$GeneRatio)
  bg_ratio_val <- parse_ratio_num(df$BgRatio)
  fold_enr <- gene_ratio_val / bg_ratio_val
  input_n <- parse_ratio_denom(df$GeneRatio)
  bg_n <- parse_ratio_denom(df$BgRatio)

  tibble(
    Term_ID = as.character(df$ID),
    Term_Name = as.character(df$Description),
    Category = "KEGG Pathway",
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
    Database = paste0("KEGG Pathway (hsa) via KEGGREST v", packageVersion("KEGGREST"), " / clusterProfiler v", packageVersion("clusterProfiler")),
    Statistical_Method = stat_desc
  ) %>%
    arrange(FDR, P_Value, desc(Fold_Enrichment))
}

kegg_std <- format_kegg(ekegg_readable, "ORA (Hypergeometric test, Benjamini-Hochberg FDR; minGSSize=10, maxGSSize=500)")
write_csv(kegg_std, file.path(res_dir, "KEGG_Results.csv"))

# Combine all primary enrichment results into Functional_Enrichment_All_Results.csv
all_combined <- bind_rows(
  read_csv(file.path(res_dir, "GO_BP_Results.csv"), show_col_types = FALSE),
  read_csv(file.path(res_dir, "GO_CC_Results.csv"), show_col_types = FALSE),
  read_csv(file.path(res_dir, "GO_MF_Results.csv"), show_col_types = FALSE),
  kegg_std
)
write_csv(all_combined, file.path(res_dir, "Functional_Enrichment_All_Results.csv"))
log_msg(sprintf("Wrote Functional_Enrichment_All_Results.csv (%d total rows across BP, CC, MF, KEGG)", nrow(all_combined)))

# Sensitivity run with minGSSize=2, maxGSSize=5000 (matching ShinyGO defaults)
ekegg_min2 <- enrichKEGG(
  gene          = entrez_ids,
  organism      = "hsa",
  keyType       = "kegg",
  pvalueCutoff  = 1.0,
  pAdjustMethod = "BH",
  minGSSize     = 2,
  maxGSSize     = 5000,
  qvalueCutoff  = 1.0,
  use_internal_data = FALSE
)
ekegg_min2_r <- setReadable(ekegg_min2, OrgDb = org.Hs.eg.db, keyType = "ENTREZID")
kegg_min2 <- format_kegg(ekegg_min2_r, "ORA (Hypergeometric test, Benjamini-Hochberg FDR; minGSSize=2, maxGSSize=5000)")
write_csv(kegg_min2, file.path(raw_dir, "clusterProfiler_KEGG_minGS2_maxGS5000.csv"))

log_msg(sprintf("  KEGG (minGS=10): total tested=%d, FDR<0.05=%d | (minGS=2): total=%d, FDR<0.05=%d",
                nrow(kegg_std), sum(kegg_std$FDR < 0.05), nrow(kegg_min2), sum(kegg_min2$FDR < 0.05)))
print(kegg_std %>% select(Term_ID, Term_Name, P_Value, FDR, Gene_Count, Fold_Enrichment, Associated_Genes))
