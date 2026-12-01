# ==============================================================================
# UPDATED PUBLICATION-READY FIGURE GENERATOR: FIGURE 6, FIGURE 7, AND FIGURE 9
# ==============================================================================
# Preserves your exact manuscript figure designs & captions while upgrading to:
#   - Corrected dataset (448 samples: 218 Normal / 230 Cancer)
#   - Leakage-free v5_FAST outputs & patient-grouped CV (232 unique patients)
#   - High-resolution 600 DPI PNG + Vector PDF outputs
#
# Figures generated:
#   - Figure 6: Contribution of Base Learners to the Meta-Learner in the
#               Proposed Super Hybrid Stacking Model (SVM-RFE 2,000 genes)
#   - Figure 7: 2x3 Grid — (A)-(C) Empirical OOF Confusion Matrices (218 N / 230 C)
#               and (D)-(F) Empirical OOF ROC Curves for Boruta, SVM-RFE, LIME
#   - Figure 9: Cross-Validation of the Final 13-Gene Signature Using SHS
#               (A) Pooled OOF Confusion Matrix (218 N / 230 C)
#               (B) Cross-Validated Mean ROC Curve (AUC mean only; no ± SD band)
#
# Requirements:
#   pip install numpy pandas matplotlib scikit-learn xgboost
# ==============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION (PORTABLE REPO-RELATIVE PATHS)
# ==============================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "ml_pipeline")
INTERSECTION_DIR = os.path.join(PROJECT_ROOT, "results", "gene_intersection")

# Corrected expression matrix (448 samples: 218 Normal, 230 Cancer)
COMBINED_CSV = os.path.join(DATA_DIR, "combined_combat_preprocessed.csv")

# Patient-grouped fold assignments from v5_FAST (for Figure 9 patient-grouped CV)
SAMPLE_FOLD_CSV = os.path.join(RESULTS_DIR, "01_Sample_Fold_Assignments.csv")

# Figure 6 input: SVM-RFE 2000-gene list (from v5_FAST Final_Full_Subsets)
SVM_RFE_2000_CSV = os.path.join(
    RESULTS_DIR, "Final_Full_Subsets", "SVM_RFE", "SVM_RFE_2000_genes.csv"
)

# Figure 7 input: Empirical OOF predictions from v5_FAST
OOF_PRED_CSV = os.path.join(
    RESULTS_DIR, "07a_Empirical_OOF_Predictions_2000_Genes.csv"
)

# Figure 9 input: Final 13-gene signature CSV
FINAL_13_GENE_CSV = os.path.join(INTERSECTION_DIR, "Final_Common_Genes_ML_DEG.csv")

# Output directory for all regenerated figures & tables
FIG_OUT_DIR = os.path.join(PROJECT_ROOT, "figures", "Publication_Figures_Final")
os.makedirs(FIG_OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
DPI = 600


# ==============================================================================
# 2. SHARED HELPER: EXACT SUPER HYBRID STACKING MODEL ARCHITECTURE
# ==============================================================================
def build_super_hybrid_model(random_state=42):
    rf_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=700, max_depth=None, max_features="sqrt",
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        ))
    ])

    et_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=700, max_depth=None, max_features="sqrt",
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        ))
    ])

    xgb_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_lambda=1,
            tree_method="hist", objective="binary:logistic", eval_metric="logloss",
            random_state=random_state, n_jobs=-1
        ))
    ])

    svm_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            C=1.0, kernel="rbf", gamma="scale", probability=True,
            class_weight="balanced", random_state=random_state
        ))
    ])

    lda_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    ])

    meta_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0, max_iter=3000, solver="liblinear", random_state=random_state
        ))
    ])

    # Outer n_jobs=1 avoids macOS nested-parallelism deadlocks while inner trees use all cores
    return StackingClassifier(
        estimators=[
            ("rf", rf_model),
            ("et", et_model),
            ("xgb", xgb_model),
            ("svm", svm_model),
            ("lda", lda_model),
        ],
        final_estimator=meta_lr,
        stack_method="predict_proba",
        passthrough=False,
        cv=5,
        n_jobs=1,
    )


def find_gene_column(df):
    candidates = [
        "Final_Common_Gene", "Common_Gene", "Consensus_Gene",
        "Gene", "gene", "GENE", "Gene_Name", "Gene_Symbol", "Symbol", "Feature"
    ]
    for col in candidates:
        if col in df.columns:
            return col
    if df.shape[1] == 1:
        return df.columns[0]
    raise ValueError(f"Could not identify gene column. Available columns: {df.columns.tolist()}")


# ==============================================================================
# 3. FIGURE 6: BASE LEARNER CONTRIBUTION TO META-LEARNER (SHS, SVM-RFE 2000)
# ==============================================================================
def generate_figure_6():
    print("\n" + "=" * 80)
    print("GENERATING FIGURE 6 — BASE LEARNER CONTRIBUTION TO META-LEARNER")
    print("=" * 80)

    if not os.path.exists(COMBINED_CSV):
        print(f"SKIP Figure 6: {COMBINED_CSV} not found.")
        return
    if not os.path.exists(SVM_RFE_2000_CSV):
        print(f"SKIP Figure 6: {SVM_RFE_2000_CSV} not found.")
        return

    df_expr = pd.read_csv(COMBINED_CSV)
    df_expr.columns = df_expr.columns.astype(str).str.strip()
    df_expr = df_expr.loc[:, ~df_expr.columns.duplicated()]

    y = df_expr["target"].astype(int).to_numpy()
    assert (y == 0).sum() == 218 and (y == 1).sum() == 230, (
        f"Expected 218 Normal / 230 Cancer, found {(y==0).sum()} / {(y==1).sum()}"
    )

    df_sub = pd.read_csv(SVM_RFE_2000_CSV)
    df_sub.columns = df_sub.columns.astype(str).str.strip()

    # Supports both v5_FAST gene-list CSV ('Gene' column) and wide expression CSV
    if "Gene" in df_sub.columns and df_sub.shape[1] <= 5:
        selected_genes = df_sub["Gene"].dropna().astype(str).str.strip().tolist()[:2000]
        X_subset = df_expr[selected_genes].copy()
    else:
        drop_c = [c for c in ["target", "Batch", "Patient_ID"] if c in df_sub.columns]
        X_subset = df_sub.drop(columns=drop_c).copy()

    X_subset = X_subset.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    print(f"Loaded SVM-RFE subset: {X_subset.shape[0]} samples x {X_subset.shape[1]} genes")

    # Apply RobustScaler (matching v5_FAST preprocessing)
    X_imp = SimpleImputer(strategy="median").fit_transform(X_subset)
    X_scaled = RobustScaler().fit_transform(X_imp)

    model = build_super_hybrid_model(RANDOM_STATE)
    print("Fitting Super Hybrid Stacking model on corrected 448 samples...")
    model.fit(X_scaled, y)

    meta_lr = model.final_estimator_.named_steps["classifier"]
    coefficients = meta_lr.coef_[0]
    base_learners = ["RF", "ET", "XGB", "SVM", "LDA"]

    importance_df = pd.DataFrame({
        "Base_Learner": base_learners,
        "Coefficient": coefficients,
        "Absolute_Coefficient": np.abs(coefficients),
    }).sort_values("Absolute_Coefficient", ascending=False).reset_index(drop=True)

    print("\nMeta-Learner Coefficients:")
    print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    csv_out = os.path.join(FIG_OUT_DIR, "Figure_6_Super_Hybrid_Meta_Learner_Coefficients.csv")
    importance_df.to_csv(csv_out, index=False)

    # Horizontal Bar Plot (preserving your exact Figure 6 style)
    plot_df = importance_df.sort_values("Absolute_Coefficient", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(
        plot_df["Base_Learner"],
        plot_df["Absolute_Coefficient"],
        height=0.62,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
    )

    ax.set_xlabel("Importance (|Coefficient|)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Base Learners", fontsize=13, fontweight="bold")

    max_val = plot_df["Absolute_Coefficient"].max()
    for bar, val in zip(bars, plot_df["Absolute_Coefficient"]):
        ax.text(
            val + (max_val * 0.015),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.30)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    png_out = os.path.join(FIG_OUT_DIR, "Figure_6_Super_Hybrid_Base_Learner_Contribution.png")
    pdf_out = os.path.join(FIG_OUT_DIR, "Figure_6_Super_Hybrid_Base_Learner_Contribution.pdf")
    fig.savefig(png_out, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 6 -> {png_out} & {pdf_out}")


# ==============================================================================
# 4. FIGURE 7: 2x3 GRID — CONFUSION MATRICES (A-C) & ROC CURVES (D-F)
# ==============================================================================
def generate_figure_7():
    print("\n" + "=" * 80)
    print("GENERATING FIGURE 7 — 2000-GENE OOF CONFUSION MATRICES (A-C) & ROC (D-F)")
    print("=" * 80)

    if not os.path.exists(OOF_PRED_CSV):
        print(f"SKIP Figure 7: {OOF_PRED_CSV} not found.")
        return

    oof = pd.read_csv(OOF_PRED_CSV)
    fs_methods = ["Boruta", "SVM-RFE", "LIME"]
    cm_titles = ["(A) Boruta", "(B) SVM-RFE", "(C) LIME"]
    roc_titles = ["(D) Boruta ROC Curve", "(E) SVM-RFE ROC Curve", "(F) LIME ROC Curve"]
    roc_colors = {"Boruta": "#1f77b4", "SVM-RFE": "#d62728", "LIME": "#2ca02c"}

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5))

    for col_i, fs in enumerate(fs_methods):
        sub = oof[oof["Feature_Selection"] == fs]
        y_true = sub["True_Label"].astype(int).to_numpy()
        y_pred = sub["Predicted_Label"].astype(int).to_numpy()
        y_prob = sub["Prob_Cancer"].astype(float).to_numpy()

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        assert (tn + fp) == 218 and (fn + tp) == 230, (
            f"Unexpected row sums in {fs}: Normal={tn+fp}, Cancer={fn+tp}"
        )

        # --- Top Row (A-C): Confusion Matrix ---
        ax_cm = axes[0, col_i]
        im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
        cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=9)

        ax_cm.set(
            xticks=[0, 1], yticks=[0, 1],
            xticklabels=["Normal", "Cancer"],
            yticklabels=["Normal", "Cancer"],
        )
        ax_cm.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax_cm.set_ylabel("True Label" if col_i == 0 else "", fontsize=11, fontweight="bold")
        ax_cm.set_title(cm_titles[col_i], fontsize=13, fontweight="bold", pad=10)
        ax_cm.tick_params(axis="both", labelsize=10)

        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax_cm.text(
                    c, r, f"{cm[r, c]}",
                    ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if cm[r, c] > thresh else "black",
                )

        # --- Bottom Row (D-F): Empirical OOF ROC Curve ---
        ax_roc = axes[1, col_i]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)

        ax_roc.plot(
            fpr, tpr, linewidth=2.8, color=roc_colors[fs],
            label=f"SHS + {fs}\n(AUC = {roc_auc:.4f})"
        )
        ax_roc.plot(
            [0, 1], [0, 1], linestyle="--", linewidth=1.6, color="black",
            label="No-skill classifier"
        )
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.02)
        ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11, fontweight="bold")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)" if col_i == 0 else "", fontsize=11, fontweight="bold")
        ax_roc.set_title(roc_titles[col_i], fontsize=13, fontweight="bold", pad=10)
        ax_roc.grid(True, linestyle=":", alpha=0.35)
        ax_roc.legend(loc="lower right", fontsize=9.5, frameon=True)
        ax_roc.tick_params(axis="both", labelsize=10)

        print(f"  {fs:<7}: TN={tn}, FP={fp}, FN={fn}, TP={tp} | Pooled OOF AUC={roc_auc:.4f}")

    plt.tight_layout(h_pad=2.5, w_pad=2.2)
    png_out = os.path.join(FIG_OUT_DIR, "Figure_7_SHS_2000_Genes_CM_and_ROC.png")
    pdf_out = os.path.join(FIG_OUT_DIR, "Figure_7_SHS_2000_Genes_CM_and_ROC.pdf")
    fig.savefig(png_out, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 7 -> {png_out} & {pdf_out}")


# ==============================================================================
# 5. FIGURE 9: 5-FOLD PATIENT-GROUPED CV OF FINAL 13-GENE SIGNATURE (SHS)
# ==============================================================================
def generate_figure_9():
    print("\n" + "=" * 80)
    print("GENERATING FIGURE 9 — FINAL 13-GENE SIGNATURE (SHS, PATIENT-GROUPED CV)")
    print("=" * 80)

    if not os.path.exists(COMBINED_CSV):
        print(f"SKIP Figure 9: {COMBINED_CSV} not found.")
        return
    if not os.path.exists(FINAL_13_GENE_CSV):
        print(f"SKIP Figure 9: {FINAL_13_GENE_CSV} not found. Update FINAL_13_GENE_CSV path.")
        return

    df = pd.read_csv(COMBINED_CSV)
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    y = df["target"].astype(int).to_numpy()
    assert (y == 0).sum() == 218 and (y == 1).sum() == 230, (
        f"Expected 218 Normal / 230 Cancer, found {(y==0).sum()} / {(y==1).sum()}"
    )

    # Load 13-gene signature
    gene_df = pd.read_csv(FINAL_13_GENE_CSV)
    gene_col = find_gene_column(gene_df)
    final_genes = list(dict.fromkeys(
        g for g in gene_df[gene_col].dropna().astype(str).str.strip() if g != ""
    ))
    print(f"Loaded {len(final_genes)} signature genes: {', '.join(final_genes)}")

    missing = [g for g in final_genes if g not in df.columns]
    if missing:
        raise ValueError(f"Genes missing from expression matrix: {missing}")

    X = df[final_genes].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)

    # Use Patient-Grouped CV via 01_Sample_Fold_Assignments.csv if available
    groups = None
    if os.path.exists(SAMPLE_FOLD_CSV):
        sfa = pd.read_csv(SAMPLE_FOLD_CSV)
        if len(sfa) == len(df) and "Patient_ID" in sfa.columns:
            groups = sfa["Patient_ID"].astype(str).to_numpy()
            print(f"Using Patient-Grouped StratifiedGroupKFold ({len(np.unique(groups))} unique patients).")

    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        splits = list(cv.split(X, y, groups))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        splits = list(cv.split(X, y))

    shs_proto = build_super_hybrid_model(RANDOM_STATE)
    oof_true, oof_pred, oof_prob = [], [], []
    fold_results = []
    mean_fpr = np.linspace(0, 1, 500)
    tprs = []

    for fold, (tr_idx, te_idx) in enumerate(splits, start=1):
        # Strictly inside-fold imputation & scaling
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X[tr_idx])
        X_te = imp.transform(X[te_idx])

        sc = RobustScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        y_tr, y_te = y[tr_idx], y[te_idx]

        clf = clone(shs_proto)
        clf.fit(X_tr, y_tr)
        pos_idx = list(clf.classes_).index(1)
        prob = clf.predict_proba(X_te)[:, pos_idx]
        pred = (prob >= 0.5).astype(int)

        acc = accuracy_score(y_te, pred)
        prec = precision_score(y_te, pred, zero_division=0)
        rec = recall_score(y_te, pred, zero_division=0)
        f1 = f1_score(y_te, pred, zero_division=0)
        auc_val = roc_auc_score(y_te, prob)

        fold_results.append({
            "Fold": fold, "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1": f1, "ROC_AUC": auc_val
        })
        oof_true.extend(y_te.tolist())
        oof_pred.extend(pred.tolist())
        oof_prob.extend(prob.tolist())

        fpr, tpr, _ = roc_curve(y_te, prob)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

        print(f"  Fold {fold}/5 -> Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, AUC={auc_val:.4f}")

    fold_df = pd.DataFrame(fold_results)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    auc_mean = float(fold_df["ROC_AUC"].mean())

    cm = confusion_matrix(oof_true, oof_pred, labels=[0, 1])
    assert cm[0].sum() == 218 and cm[1].sum() == 230, (
        f"Unexpected CM row sums: Normal={cm[0].sum()}, Cancer={cm[1].sum()}"
    )

    # Save CSV summaries
    fold_df.to_csv(os.path.join(FIG_OUT_DIR, "Figure_9_5Fold_Metrics.csv"), index=False)
    summary_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Mean": [fold_df[c].mean() for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]],
        "SD": [fold_df[c].std(ddof=1) for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]],
    })
    summary_df.to_csv(os.path.join(FIG_OUT_DIR, "Figure_9_5Fold_Summary_Mean_SD.csv"), index=False)
    pd.DataFrame(cm, index=["True_Normal", "True_Cancer"], columns=["Predicted_Normal", "Predicted_Cancer"]).to_csv(
        os.path.join(FIG_OUT_DIR, "Figure_9_Confusion_Matrix.csv")
    )

    # Plot Figure 9 (preserving your exact 1x2 layout, mean AUC only, no ± SD band)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

    # Panel (A): Confusion Matrix
    ax = axes[0]
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Normal", "Cancer"],
        yticklabels=["Normal", "Cancer"],
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title("(A) Confusion Matrix", fontsize=15, fontweight="bold", pad=12)
    ax.tick_params(axis="both", labelsize=11)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center",
                fontsize=20, fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    # Panel (B): Cross-Validated ROC Curve (Mean AUC only; no ± SD)
    ax = axes[1]
    ax.plot(
        mean_fpr, mean_tpr, linewidth=3, color="#1f77b4",
        label=f"Super Hybrid Stacking (AUC = {auc_mean:.4f})"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.8, color="black", label="No-skill classifier")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title("(B) Receiver Operating Characteristic Curve", fontsize=15, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="lower right", fontsize=10, frameon=True)

    plt.tight_layout()
    png_out = os.path.join(FIG_OUT_DIR, "Figure_9_Final_13_Gene_Super_Hybrid.png")
    pdf_out = os.path.join(FIG_OUT_DIR, "Figure_9_Final_13_Gene_Super_Hybrid.pdf")
    fig.savefig(png_out, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 9 -> {png_out} & {pdf_out}")
    print("\nFigure 9 Summary:")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# ==============================================================================
# 6. MAIN
# ==============================================================================
if __name__ == "__main__":
    generate_figure_6()
    generate_figure_7()
    generate_figure_9()
    print(f"\nALL FIGURES SAVED IN: {FIG_OUT_DIR}")
