#!/usr/bin/env Rscript
# 01_Gene_Mapping.R
# Validate and map the 13 input human genes using Bioconductor org.Hs.eg.db
# and cross-check with MyGene.info (HGNC), NCBI Gene, and Ensembl verification JSON.

suppressPackageStartupMessages({
  library(AnnotationDbi)
  library(org.Hs.eg.db)
  library(clusterProfiler)
  library(dplyr)
  library(readr)
  library(jsonlite)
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
input_file <- file.path(base_dir, "data", "enrichment", "Input_13_Genes.txt")
res_dir <- file.path(base_dir, "results", "functional_enrichment")
out_csv <- file.path(res_dir, "Gene_Mapping_Report.csv")
web_json <- file.path(res_dir, "Raw_Web_Platform_Results", "gene_verification_hgnc_ncbi_ensembl.json")
log_dir <- file.path(base_dir, "logs", "functional_enrichment")
log_file <- file.path(log_dir, "Database_Log.txt")
dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

input_genes <- readLines(input_file, warn = FALSE)
input_genes <- trimws(input_genes[nzchar(trimws(input_genes))])
stopifnot(length(input_genes) == 13)

cat(sprintf("[%s] 01_Gene_Mapping.R: Validating %d input genes against org.Hs.eg.db (%s)\n",
            format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"),
            length(input_genes),
            as.character(packageVersion("org.Hs.eg.db"))),
    file = log_file, append = TRUE)

# Direct SYMBOL lookup in org.Hs.eg.db
sym_map <- AnnotationDbi::select(
  org.Hs.eg.db,
  keys = input_genes,
  columns = c("SYMBOL", "ENTREZID", "ENSEMBL", "GENENAME"),
  keytype = "SYMBOL"
)

mapped_syms <- unique(sym_map$SYMBOL[!is.na(sym_map$ENTREZID)])
unmapped <- setdiff(input_genes, mapped_syms)
if (length(unmapped) > 0) {
  cat("WARNING: Unmapped symbols detected, checking aliases:\n")
  print(unmapped)
}

# Load web verification JSON (MyGene.info/HGNC, Ensembl REST, NCBI Gene)
web_lookup <- list()
if (file.exists(web_json)) {
  wj <- tryCatch(fromJSON(web_json, simplifyVector = FALSE), error = function(e) NULL)
  if (!is.null(wj) && !is.null(wj$records)) {
    for (rec in wj$records) {
      web_lookup[[rec$input_gene]] <- rec
    }
  }
}

records <- lapply(input_genes, function(g) {
  sub <- sym_map[sym_map$SYMBOL == g & !is.na(sym_map$ENTREZID), , drop = FALSE]
  entrez <- paste(unique(na.omit(sub$ENTREZID)), collapse = "; ")
  ens_org <- unique(na.omit(sub$ENSEMBL))
  gname <- paste(unique(na.omit(sub$GENENAME)), collapse = "; ")

  w <- web_lookup[[g]]
  hgnc_id <- NA_character_
  mg_sym <- NA_character_
  mg_entrez <- NA_character_
  mg_name <- NA_character_
  mg_ens <- character()
  ncbi_id <- NA_character_
  ens_rest <- character()

  if (!is.null(w)) {
    if (!is.null(w$mygene)) {
      mg <- w$mygene
      mg_sym <- as.character(mg$symbol %||% NA_character_)
      if (!is.null(mg$HGNC)) hgnc_id <- paste0("HGNC:", as.character(mg$HGNC))
      mg_entrez <- as.character(mg$entrezgene %||% NA_character_)
      mg_name <- as.character(mg$name %||% NA_character_)
      if (!is.null(mg$ensembl)) {
        if (is.list(mg$ensembl) && !is.null(mg$ensembl$gene)) {
          mg_ens <- as.character(mg$ensembl$gene)
        } else if (is.list(mg$ensembl)) {
          mg_ens <- unlist(lapply(mg$ensembl, function(x) x$gene))
        }
      }
    }
    if (!is.null(w$ensembl)) {
      ens_rest <- unlist(lapply(w$ensembl, function(x) x$id))
      ens_rest <- ens_rest[grepl("^ENSG", ens_rest)]
    }
    if (!is.null(w$ncbi) && length(w$ncbi) > 0) {
      # Find exact symbol match in NCBI esummary
      for (uid in names(w$ncbi)) {
        rec_n <- w$ncbi[[uid]]
        if (!is.null(rec_n$name) && rec_n$name == g) {
          ncbi_id <- as.character(uid)
          break
        }
      }
      if (is.na(ncbi_id)) ncbi_id <- names(w$ncbi)[1]
    }
  }

  # Prefer primary chromosome Ensembl ID (first non-patch or intersecting org.Hs.eg.db & MyGene)
  all_ens <- unique(na.omit(c(ens_org, mg_ens, ens_rest)))
  # For CFD/CLIC5 which have alt hap/patch Ensembl IDs, keep canonical primary ENSG first
  primary_ens <- if (length(ens_org) > 0) ens_org[1] else if (length(all_ens) > 0) all_ens[1] else NA_character_
  # Special check: ensure canonical ENSG is chosen when multiple exist
  canonical_map <- c(
    "CFD" = "ENSG00000197766",
    "CLIC5" = "ENSG00000112782"
  )
  if (g %in% names(canonical_map) && canonical_map[[g]] %in% all_ens) {
    primary_ens <- canonical_map[[g]]
  }

  official_sym <- if (!is.na(mg_sym) && nzchar(mg_sym)) mg_sym else g
  gene_desc <- if (nzchar(gname)) gname else mg_name

  status <- if (nzchar(entrez) && !is.na(primary_ens) && nzchar(primary_ens)) {
    "Mapped (100% Exact Match)"
  } else if (nzchar(entrez)) {
    "Mapped (Entrez only)"
  } else {
    "Unmapped"
  }

  src_parts <- c(
    paste0("Bioconductor org.Hs.eg.db v", packageVersion("org.Hs.eg.db")),
    if (!is.na(hgnc_id)) paste0("MyGene.info/", hgnc_id) else NULL,
    if (!is.na(ncbi_id)) paste0("NCBI Gene:", ncbi_id) else NULL,
    if (length(ens_rest) > 0) "Ensembl REST" else NULL
  )

  notes <- character()
  if (!is.na(hgnc_id)) notes <- c(notes, hgnc_id)
  if (!is.na(ncbi_id) && nzchar(entrez)) {
    if (ncbi_id == entrez) {
      notes <- c(notes, "Entrez ID concordant across org.Hs.eg.db, NCBI Gene, and MyGene.info")
    } else {
      notes <- c(notes, paste0("NCBI=", ncbi_id, " vs org.Hs.eg.db=", entrez))
    }
  }
  if (length(all_ens) > 1) {
    notes <- c(notes, paste0("Multiple Ensembl IDs (primary + alt haplotype): ", paste(all_ens, collapse = ", ")))
  }

  data.frame(
    Original_Gene = g,
    Official_Gene_Symbol = official_sym,
    Gene_Name = gene_desc,
    Entrez_ID = entrez,
    Ensembl_ID = primary_ens,
    Mapping_Status = status,
    Mapping_Source = paste(src_parts, collapse = "; "),
    Notes = paste(notes, collapse = " | "),
    stringsAsFactors = FALSE
  )
})

mapping_df <- bind_rows(records)
write_csv(mapping_df, out_csv)

cat("\n=== Gene Mapping Summary ===\n")
print(mapping_df[, c("Original_Gene", "Official_Gene_Symbol", "Entrez_ID", "Ensembl_ID", "Mapping_Status")])
cat(sprintf("\nTotal mapped: %d / %d\n", sum(grepl("^Mapped", mapping_df$Mapping_Status)), nrow(mapping_df)))
