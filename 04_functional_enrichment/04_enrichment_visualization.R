#!/usr/bin/env Rscript
# 04_Visualization.R
# Generate publication-quality ShinyGO-style horizontal lollipop plots for:
#   - Individual panels (GO_BP, GO_CC, GO_MF, KEGG)
#   - 2x2 Composite figure (300 DPI PNG, 600 DPI PNG, vector PDF, vector SVG)
# Strictly preserves all calculated statistics and distinguishes FDR < 0.05
# significant pathways from exploratory nominal P < 0.05 results.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
  library(patchwork)
  library(cowplot)
  library(svglite)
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
raw_dir <- file.path(res_dir, "Raw_Web_Platform_Results")
fig_dir <- file.path(base_dir, "figures", "functional_enrichment")
log_dir <- file.path(base_dir, "logs", "functional_enrichment")
log_file <- file.path(log_dir, "Execution_Log.txt")
dir.create(raw_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(log_dir, showWarnings = FALSE, recursive = TRUE)

log_msg <- function(msg) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), msg),
      file = log_file, append = TRUE)
  cat(msg, "\n")
}

wrap_label <- function(txt, width = 42) {
  sapply(txt, function(s) {
    paste(strwrap(s, width = width), collapse = "\n")
  }, USE.NAMES = FALSE)
}

capitalize_first <- function(s) {
  paste0(toupper(substr(s, 1, 1)), substr(s, 2, nchar(s)))
}

# Shared color scale across all 4 panels so color strictly corresponds to -log10(FDR)
# Note: FDR = 0.05 corresponds to -log10(0.05) = 1.301.
FDR_LIMITS <- c(0.85, 1.75)
FDR_BREAKS <- c(0.90, 1.10, 1.30, 1.50, 1.70)
PALETTE_COLORS <- c("#0000FF", "#6A0DAD", "#C71585", "#FF0000")

build_panel <- function(csv_path, panel_letter, panel_title, max_terms = 15,
                        prioritize_significant = FALSE, wrap_width = 44) {
  df <- read_csv(csv_path, show_col_types = FALSE)
  n_sig <- sum(df$FDR < 0.05, na.rm = TRUE)
  min_fdr <- min(df$FDR, na.rm = TRUE)

  # Select terms with nominal P < 0.05 (all significant FDR < 0.05 included first)
  sel <- df %>%
    filter(P_Value < 0.05) %>%
    arrange(FDR, P_Value, desc(Fold_Enrichment)) %>%
    slice_head(n = max_terms)

  if (nrow(sel) == 0) {
    # Fallback empty panel notice (never fabricate terms)
    p <- ggplot() +
      annotate("text", x = 0.5, y = 0.5,
               label = "No statistically significant enrichment detected\n(FDR < 0.05)",
               size = 4.5, color = "#333333", fontface = "italic") +
      theme_void() +
      labs(title = panel_title)
    return(list(plot = p, data = sel))
  }

  sel <- sel %>%
    mutate(
      Clean_Name = capitalize_first(Term_Name),
      Clean_Name = ifelse(FDR < 0.05, paste0(Clean_Name, " *"), Clean_Name),
      Label = wrap_label(Clean_Name, width = wrap_width),
      Is_Sig = FDR < 0.05
    )

  # Order bottom-to-top for ggplot y-axis (so top of plot has highest priority/Fold Enrichment)
  if (prioritize_significant && any(sel$Is_Sig) && any(!sel$Is_Sig)) {
    sig_part <- sel %>% filter(Is_Sig) %>% arrange(Fold_Enrichment)
    exp_part <- sel %>% filter(!Is_Sig) %>% arrange(Fold_Enrichment)
    ordered_df <- bind_rows(exp_part, sig_part)
    sep_y <- nrow(exp_part) + 0.5
  } else {
    ordered_df <- sel %>% arrange(Fold_Enrichment)
    sep_y <- NULL
  }

  ordered_df$Label <- factor(ordered_df$Label, levels = ordered_df$Label)

  subtitle_txt <- if (n_sig > 0) {
    n_exp <- sum(!ordered_df$Is_Sig)
    sprintf("%d significant (* FDR < 0.05); %d exploratory (P < 0.05, FDR >= 0.05)", n_sig, n_exp)
  } else {
    sprintf("Exploratory only: 0 at FDR < 0.05 (min FDR = %.3f); top %d at P < 0.05",
            min_fdr, nrow(ordered_df))
  }

  max_fe <- max(ordered_df$Fold_Enrichment, na.rm = TRUE)
  gene_breaks <- sort(unique(ordered_df$Gene_Count))

  p <- ggplot(ordered_df, aes(x = Fold_Enrichment, y = Label)) +
    geom_segment(
      aes(x = 0, xend = Fold_Enrichment, y = Label, yend = Label, color = Neg_Log10_FDR),
      linewidth = 1.05
    ) +
    geom_point(
      aes(size = Gene_Count, color = Neg_Log10_FDR)
    ) +
    scale_color_gradientn(
      colors = PALETTE_COLORS,
      limits = FDR_LIMITS,
      breaks = FDR_BREAKS,
      labels = sprintf("%.2f", FDR_BREAKS),
      oob = scales::squish,
      name = "\u2212log10(FDR)",
      guide = guide_legend(
        order = 2,
        reverse = TRUE,
        override.aes = list(size = 4.0)
      )
    ) +
    scale_size_continuous(
      name = "N. of Genes",
      range = c(2.6, 5.2),
      breaks = gene_breaks,
      limits = c(min(gene_breaks), max(max(gene_breaks), min(gene_breaks) + 0.01)),
      labels = as.character(gene_breaks),
      guide = guide_legend(
        order = 1,
        override.aes = list(color = "#111111")
      )
    ) +
    scale_x_continuous(
      limits = c(0, max_fe * 1.10),
      expand = expansion(mult = c(0.02, 0.02))
    ) +
    labs(
      title = panel_title,
      subtitle = subtitle_txt,
      x = "Fold Enrichment",
      y = NULL
    ) +
    theme_gray(base_size = 11) +
    theme(
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "#EBEBEB", color = NA),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      axis.ticks = element_line(color = "#333333", linewidth = 0.45),
      axis.text.y = element_text(color = "#111111", size = 9.0, lineheight = 0.86),
      axis.text.x = element_text(color = "#111111", size = 9.5),
      axis.title.x = element_text(color = "#111111", size = 10.5, margin = margin(t = 5)),
      plot.title = element_text(color = "#111111", size = 13.5, face = "bold", hjust = 0.5,
                                margin = margin(b = 2)),
      plot.subtitle = element_text(color = "#444444", size = 8.5, hjust = 0.5, face = "italic",
                                   margin = margin(b = 6)),
      legend.background = element_rect(fill = "white", color = NA),
      legend.key = element_rect(fill = "white", color = NA),
      legend.title = element_text(size = 9.5, face = "bold", color = "#111111"),
      legend.text = element_text(size = 8.8, color = "#111111"),
      legend.spacing.y = unit(0.25, "cm"),
      plot.margin = margin(t = 12, r = 10, b = 10, l = 10)
    )

  if (!is.null(sep_y)) {
    p <- p +
      geom_hline(yintercept = sep_y, linetype = "dashed", color = "#555555", linewidth = 0.55) +
      annotate("text", x = max_fe * 1.07, y = sep_y + 0.18,
               label = "Significant (FDR < 0.05)", hjust = 1, vjust = 0, size = 3.0,
               fontface = "bold", color = "#990000") +
      annotate("text", x = max_fe * 1.07, y = 1.05,
               label = "Exploratory (FDR \u2265 0.05)", hjust = 1, vjust = 0, size = 2.9,
               fontface = "italic", color = "#222277")
  }

  # Add bold panel letter cleanly aligned at top-left using cowplot draw_plot_label on standalone/panel
  return(list(plot = p, data = ordered_df, letter = panel_letter))
}

log_msg("Building Panels A-D from primary clusterProfiler results...")

pan_A <- build_panel(file.path(res_dir, "GO_BP_Results.csv"), "A", "GO Biological Process (BP)", max_terms = 15, wrap_width = 50)
pan_B <- build_panel(file.path(res_dir, "GO_CC_Results.csv"), "B", "GO Cellular Component (CC)", max_terms = 16, wrap_width = 48)
pan_C <- build_panel(file.path(res_dir, "GO_MF_Results.csv"), "C", "GO Molecular Function (MF)", max_terms = 15, wrap_width = 54)
pan_D <- build_panel(file.path(res_dir, "KEGG_Results.csv"), "D", "KEGG Pathway", max_terms = 15, prioritize_significant = TRUE, wrap_width = 46)

# Save individual high-resolution panels (300 DPI)
save_single <- function(pan_obj, filename, width = 9.4, height = 6.4) {
  labeled <- cowplot::ggdraw(pan_obj$plot) +
    cowplot::draw_plot_label(pan_obj$letter, x = 0.015, y = 0.985, size = 18, fontface = "bold")
  ggsave(file.path(fig_dir, filename), labeled, width = width, height = height, dpi = 300, bg = "white")
  log_msg(sprintf("Saved individual panel: %s", filename))
}

save_single(pan_A, "GO_BP_Enrichment.png", width = 9.4, height = 6.4)
save_single(pan_B, "GO_CC_Enrichment.png", width = 9.2, height = 6.4)
save_single(pan_C, "GO_MF_Enrichment.png", width = 9.8, height = 6.8)
save_single(pan_D, "KEGG_Enrichment.png",  width = 8.8, height = 5.6)

# Build 2x2 composite figure with cowplot (cleanest control over panel letters A, B, C, D)
add_panel_tag <- function(p, letter) {
  cowplot::ggdraw(p) +
    cowplot::draw_plot_label(label = letter, x = 0.01, y = 0.99, size = 20, fontface = "bold", color = "#111111")
}

grid_2x2 <- cowplot::plot_grid(
  add_panel_tag(pan_A$plot, "A"),
  add_panel_tag(pan_B$plot, "B"),
  add_panel_tag(pan_C$plot, "C"),
  add_panel_tag(pan_D$plot, "D"),
  ncol = 2, nrow = 2, align = "none"
)

footnote_grob <- cowplot::ggdraw() +
  cowplot::draw_label(
    paste0(
      "Note: ORA hypergeometric test with Benjamini\u2013Hochberg FDR (n = 13 human genes; clusterProfiler v",
      packageVersion("clusterProfiler"), ", org.Hs.eg.db v", packageVersion("org.Hs.eg.db"),
      ").  * indicates statistically significant enrichment (FDR < 0.05; \u2212log10(FDR) > 1.301).  ",
      "Terms without * are exploratory (nominal P < 0.05, FDR \u2265 0.05)."
    ),
    x = 0.5, y = 0.5, size = 9.5, color = "#333333"
  )

composite_fig <- cowplot::plot_grid(
  grid_2x2,
  footnote_grob,
  ncol = 1,
  rel_heights = c(1, 0.035)
) +
  theme(plot.background = element_rect(fill = "white", color = NA))

# Save all 4 required composite formats
out_300 <- file.path(fig_dir, "Functional_Enrichment_13_Genes_Composite.png")
out_600 <- file.path(fig_dir, "Functional_Enrichment_13_Genes_Composite_600dpi.png")
out_pdf <- file.path(fig_dir, "Functional_Enrichment_13_Genes_Composite.pdf")
out_svg <- file.path(fig_dir, "Functional_Enrichment_13_Genes_Composite.svg")

ggsave(out_300, composite_fig, width = 18.2, height = 12.2, dpi = 300, bg = "white")
ggsave(out_600, composite_fig, width = 18.2, height = 12.2, dpi = 600, bg = "white")
ggsave(out_pdf, composite_fig, width = 18.2, height = 12.2, device = cairo_pdf, bg = "white")
ggsave(out_svg, composite_fig, width = 18.2, height = 12.2, device = svglite::svglite, bg = "white")

log_msg("Successfully generated all 8 figure files in Figures/.")

# Save exact plotted term selection table for QC verification
plotted_summary <- bind_rows(
  pan_A$data %>% mutate(Panel = "A"),
  pan_B$data %>% mutate(Panel = "B"),
  pan_C$data %>% mutate(Panel = "C"),
  pan_D$data %>% mutate(Panel = "D")
) %>%
  select(Panel, Term_ID, Term_Name, Category, P_Value, FDR, Gene_Count, Fold_Enrichment, Associated_Genes, Significance_Status)

write_csv(plotted_summary, file.path(raw_dir, "Plotted_Terms_Verification.csv"))
