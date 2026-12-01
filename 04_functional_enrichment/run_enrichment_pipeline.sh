#!/usr/bin/env bash
# Reproducible Master Execution Pipeline
# Functional Enrichment Analysis of 13 Human Candidate Genes

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
echo "Running functional enrichment pipeline in: ${PROJECT_DIR}"

# Step 0: Optional online gene verification & web platform queries
python3 "${SCRIPT_DIR}/00_web_enrichment_and_mapping.py"

# Select Rscript runner (uses micromamba bio_enrich env if available, else system Rscript)
if command -v micromamba >/dev/null 2>&1 && micromamba env list | grep -qE '^\s*bio_enrich\b'; then
  R_RUNNER=(micromamba run -n bio_enrich Rscript)
else
  R_RUNNER=(Rscript)
fi

# Steps 1-5: Bioconductor & ggplot2 R pipeline
"${R_RUNNER[@]}" "${SCRIPT_DIR}/01_gene_mapping.R"
"${R_RUNNER[@]}" "${SCRIPT_DIR}/02_go_enrichment.R"
"${R_RUNNER[@]}" "${SCRIPT_DIR}/03_kegg_enrichment.R"
"${R_RUNNER[@]}" "${SCRIPT_DIR}/04_enrichment_visualization.R"
"${R_RUNNER[@]}" "${SCRIPT_DIR}/05_quality_control.R"

echo "Pipeline completed successfully."
