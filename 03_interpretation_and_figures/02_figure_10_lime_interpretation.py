# ============================================================
# FIGURE 10
# LIME-BASED INTERPRETATION OF THE PROPOSED SUPER HYBRID
# STACKING MODEL
#
# FINAL 13-GENE SIGNATURE
#
# ------------------------------------------------------------
# PANEL A:
# LIME contribution of ALL 13 FINAL GENES
#
# PANEL B:
# Prediction probabilities + ALL 13 gene values
#
# Red   = Cancer-supporting contribution
# Green = Normal-supporting contribution
#
# Validation:
# Stratified 5-Fold Cross-Validation
#
# Representative sample:
# Correctly predicted Cancer sample whose OOF Cancer
# probability is closest to 0.97
#
# IMPORTANT:
# - No manually inserted LIME values
# - No manually inserted prediction probability
# - No artificial data
# - All 13 genes are displayed
# - LIME is calculated using the corresponding training fold
# - Representative sample is held out from model training
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis
)

from sklearn.impute import (
    SimpleImputer
)

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.pipeline import (
    Pipeline
)

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.svm import (
    SVC
)

from sklearn.model_selection import (
    StratifiedKFold
)

from xgboost import (
    XGBClassifier
)

from lime.lime_tabular import (
    LimeTabularExplainer
)


# ============================================================
# 2. PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

EXPRESSION_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "combined_combat_preprocessed.csv"
)

FINAL_GENE_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "gene_intersection",
    "Final_Common_Genes_ML_DEG.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "figures",
    "Figure_10_LIME_Super_Hybrid"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# 3. OUTPUT FILES
# ============================================================

FIGURE_PNG = os.path.join(
    OUTPUT_DIR,
    "Figure_10_LIME_Super_Hybrid_13_Genes.png"
)

FIGURE_PDF = os.path.join(
    OUTPUT_DIR,
    "Figure_10_LIME_Super_Hybrid_13_Genes.pdf"
)

OOF_RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_10_5Fold_OOF_Predictions.csv"
)

LIME_RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_10_LIME_All_13_Gene_Contributions.csv"
)

SAMPLE_FEATURE_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_10_All_13_Gene_Values.csv"
)

REPRESENTATIVE_SAMPLE_FILE = os.path.join(
    OUTPUT_DIR,
    "Figure_10_Representative_Sample_Prediction.csv"
)


# ============================================================
# 4. SETTINGS
# ============================================================

RANDOM_STATE = 42

N_SPLITS = 5

TARGET_PROBABILITY = 0.97

# EXACTLY 13 FINAL GENES
N_FINAL_GENES = 13

# LIME perturbation samples
LIME_NUM_SAMPLES = 5000


# ============================================================
# 5. HEADER
# ============================================================

print("=" * 75)
print("FIGURE 10 — LIME INTERPRETATION")
print("FINAL 13-GENE SIGNATURE")
print("=" * 75)

print("\nExpression file:")
print(EXPRESSION_FILE)

print("\nFinal gene file:")
print(FINAL_GENE_FILE)

print("\nOutput directory:")
print(OUTPUT_DIR)


# ============================================================
# 6. CHECK INPUT FILES
# ============================================================

if not os.path.exists(
    EXPRESSION_FILE
):

    raise FileNotFoundError(
        "\nExpression file not found:\n"
        f"{EXPRESSION_FILE}"
    )


if not os.path.exists(
    FINAL_GENE_FILE
):

    raise FileNotFoundError(
        "\nFinal gene file not found:\n"
        f"{FINAL_GENE_FILE}"
    )


# ============================================================
# 7. LOAD EXPRESSION DATA
# ============================================================

print("\n" + "=" * 75)
print("LOADING EXPRESSION DATA")
print("=" * 75)

df = pd.read_csv(
    EXPRESSION_FILE
)

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)

print("\nOriginal data shape:")
print(df.shape)


# ============================================================
# 8. CHECK TARGET COLUMN
# ============================================================

if "target" not in df.columns:

    raise ValueError(
        "'target' column not found in "
        "Common_Genes_Expression.csv."
    )


# ============================================================
# 9. LOAD FINAL GENE FILE
# ============================================================

print("\n" + "=" * 75)
print("LOADING FINAL 13-GENE SIGNATURE")
print("=" * 75)

gene_df = pd.read_csv(
    FINAL_GENE_FILE
)

gene_df.columns = (
    gene_df.columns
    .astype(str)
    .str.strip()
)

print("\nFinal gene file shape:")
print(gene_df.shape)

print("\nFinal gene file columns:")
print(gene_df.columns.tolist())


# ============================================================
# 10. IDENTIFY GENE COLUMN
# ============================================================

possible_gene_columns = [

    "Final_Common_Gene",

    "Gene",

    "gene",

    "Gene Symbol",

    "gene_symbol",

    "Symbol",

    "symbol"
]

gene_column = None


for col in possible_gene_columns:

    if col in gene_df.columns:

        gene_column = col

        break


# If only one column exists,
# automatically use it.
if (
    gene_column is None
    and len(gene_df.columns) == 1
):

    gene_column = gene_df.columns[0]


if gene_column is None:

    raise ValueError(

        "Could not identify the gene column "
        "in Final_Common_Genes_ML_DEG.csv.\n\n"

        f"Available columns:\n"
        f"{gene_df.columns.tolist()}"
    )


print("\nGene column identified:")
print(gene_column)


# ============================================================
# 11. EXTRACT FINAL GENES
# ============================================================

final_genes = (

    gene_df[gene_column]

    .dropna()

    .astype(str)

    .str.strip()

    .tolist()
)


# Remove duplicates while preserving order
final_genes = list(
    dict.fromkeys(
        final_genes
    )
)


print("\nFinal genes:")

for i, gene in enumerate(
    final_genes,
    start=1
):

    print(
        f"{i:2d}. {gene}"
    )


print("\nNumber of final genes:")
print(len(final_genes))


# ============================================================
# 12. VALIDATE EXACTLY 13 GENES
# ============================================================

if len(final_genes) != N_FINAL_GENES:

    raise ValueError(

        f"Expected exactly {N_FINAL_GENES} "
        f"final genes, but found "
        f"{len(final_genes)}."
    )


# ============================================================
# 13. GENE COLUMN RESOLUTION
# ============================================================

def resolve_gene_column(
    gene,
    columns
):

    # Exact match
    if gene in columns:

        return gene


    # Handle pandas duplicate suffix:
    # GENE -> GENE.1 / GENE.2
    matches = [

        col

        for col in columns

        if col.startswith(
            gene + "."
        )
    ]


    if len(matches) == 1:

        return matches[0]


    return None


# ============================================================
# 14. MATCH FINAL GENES TO EXPRESSION DATA
# ============================================================

resolved_genes = []

missing_genes = []


for gene in final_genes:

    resolved = resolve_gene_column(

        gene,

        df.columns.tolist()
    )


    if resolved is None:

        missing_genes.append(
            gene
        )

    else:

        resolved_genes.append(
            resolved
        )


if missing_genes:

    raise ValueError(

        "The following final genes "
        "were not found in the expression file:\n\n"

        + "\n".join(
            missing_genes
        )
    )


print(
    "\n" + "=" * 75
)

print(
    "GENE MATCHING"
)

print(
    "=" * 75
)


for original, resolved in zip(

    final_genes,

    resolved_genes

):

    print(
        f"{original:20s} -> {resolved}"
    )


# ============================================================
# 15. CREATE EXPRESSION MATRIX
# ============================================================

X = df[
    resolved_genes
].copy()


y_raw = df[
    "target"
].copy()


# ============================================================
# 16. NUMERIC CONVERSION
# ============================================================

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)


X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 17. TARGET INSPECTION
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "TARGET INFORMATION"
)

print(
    "=" * 75
)


print(
    "\nOriginal target values:"
)

print(
    y_raw.value_counts()
)


unique_targets = list(
    pd.unique(
        y_raw
    )
)


print(
    "\nUnique target labels:"
)

print(
    unique_targets
)


# ============================================================
# 18. CONVERT TARGET TO BINARY
# ============================================================

if set(unique_targets).issubset(
    {0, 1, 0.0, 1.0}
):

    y = y_raw.astype(
        int
    )

    NORMAL_CLASS = 0

    CANCER_CLASS = 1


else:

    y_string = (

        y_raw

        .astype(str)

        .str.strip()

        .str.lower()
    )


    cancer_mask = (
        y_string.str.contains(
            "cancer|tumor|tumour",
            regex=True
        )
    )


    normal_mask = (
        y_string.str.contains(
            "normal|control",
            regex=True
        )
    )


    if (
        cancer_mask.sum() == 0
        or normal_mask.sum() == 0
    ):

        raise ValueError(

            "Could not identify Normal "
            "and Cancer classes.\n\n"

            f"Found labels:\n"
            f"{unique_targets}"
        )


    y = pd.Series(

        np.where(
            cancer_mask,
            1,
            0
        ),

        index=y_raw.index
    )


    NORMAL_CLASS = 0

    CANCER_CLASS = 1


print(
    "\nBinary target distribution:"
)

print(
    y.value_counts()
)


# ============================================================
# 19. SUPER HYBRID MODEL
# ============================================================

def build_super_hybrid():

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    rf = RandomForestClassifier(

        n_estimators=700,

        max_depth=None,

        max_features="sqrt",

        class_weight="balanced_subsample",

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    # --------------------------------------------------------
    # EXTRA TREES
    # --------------------------------------------------------

    et = ExtraTreesClassifier(

        n_estimators=700,

        max_depth=None,

        max_features="sqrt",

        class_weight="balanced_subsample",

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    xgb = XGBClassifier(

        n_estimators=300,

        max_depth=3,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        min_child_weight=1,

        reg_lambda=1,

        objective="binary:logistic",

        eval_metric="logloss",

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    # --------------------------------------------------------
    # SVM
    # --------------------------------------------------------

    svm = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",

                StandardScaler()
            ),

            (
                "svc",

                SVC(

                    C=1.0,

                    kernel="rbf",

                    gamma="scale",

                    probability=True,

                    class_weight="balanced",

                    random_state=RANDOM_STATE
                )
            )
        ]
    )


    # --------------------------------------------------------
    # LDA
    # --------------------------------------------------------

    lda = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",

                StandardScaler()
            ),

            (
                "lda",

                LinearDiscriminantAnalysis(

                    solver="lsqr",

                    shrinkage="auto"
                )
            )
        ]
    )


    # --------------------------------------------------------
    # LOGISTIC REGRESSION META-LEARNER
    # --------------------------------------------------------

    meta_learner = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",

                StandardScaler()
            ),

            (
                "classifier",

                LogisticRegression(

                    C=1.0,

                    max_iter=3000,

                    solver="liblinear",

                    random_state=RANDOM_STATE
                )
            )
        ]
    )


    # --------------------------------------------------------
    # PROPOSED SUPER HYBRID STACKING
    # --------------------------------------------------------

    model = StackingClassifier(

        estimators=[

            (
                "rf",
                rf
            ),

            (
                "et",
                et
            ),

            (
                "xgb",
                xgb
            ),

            (
                "svm",
                svm
            ),

            (
                "lda",
                lda
            )
        ],

        final_estimator=meta_learner,

        stack_method="predict_proba",

        passthrough=False,

        cv=5,

        n_jobs=-1
    )


    return model


# ============================================================
# 20. STRATIFIED 5-FOLD OOF PREDICTION
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "GENERATING 5-FOLD OUT-OF-FOLD PREDICTIONS"
)

print(
    "=" * 75
)


skf = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=RANDOM_STATE
)


oof_predictions = np.zeros(
    len(y),
    dtype=int
)


oof_probabilities = np.zeros(
    len(y),
    dtype=float
)


oof_fold = np.zeros(
    len(y),
    dtype=int
)


fold_models = {}


# ============================================================
# 21. OUTER CV LOOP
# ============================================================

for fold_number, (
    train_idx,
    valid_idx
) in enumerate(

    skf.split(
        X,
        y
    ),

    start=1

):

    print(
        f"\nFold {fold_number}/{N_SPLITS}"
    )


    X_train = X.iloc[
        train_idx
    ].copy()


    X_valid = X.iloc[
        valid_idx
    ].copy()


    y_train = y.iloc[
        train_idx
    ].copy()


    y_valid = y.iloc[
        valid_idx
    ].copy()


    # --------------------------------------------------------
    # Build NEW model for this fold
    # --------------------------------------------------------

    model = build_super_hybrid()


    # --------------------------------------------------------
    # Fit ONLY training fold
    # --------------------------------------------------------

    model.fit(

        X_train,

        y_train
    )


    # --------------------------------------------------------
    # Predict validation fold
    # --------------------------------------------------------

    valid_predictions = (

        model.predict(
            X_valid
        )
    )


    valid_probabilities = (

        model.predict_proba(
            X_valid
        )
    )


    model_classes = list(
        model.classes_
    )


    cancer_index = (
        model_classes.index(
            CANCER_CLASS
        )
    )


    cancer_probs = (

        valid_probabilities[
            :,
            cancer_index
        ]
    )


    # --------------------------------------------------------
    # Store OOF predictions
    # --------------------------------------------------------

    oof_predictions[
        valid_idx
    ] = valid_predictions


    oof_probabilities[
        valid_idx
    ] = cancer_probs


    oof_fold[
        valid_idx
    ] = fold_number


    # --------------------------------------------------------
    # Store model
    # --------------------------------------------------------

    fold_models[
        fold_number
    ] = {

        "model":
            model,

        "train_idx":
            train_idx,

        "valid_idx":
            valid_idx
    }


    print(
        f"Validation samples: "
        f"{len(valid_idx)}"
    )


# ============================================================
# 22. SAVE OOF RESULTS
# ============================================================

oof_df = pd.DataFrame({

    "Sample_Index":
        np.arange(
            len(y)
        ),

    "True_Class":
        y.values,

    "Predicted_Class":
        oof_predictions,

    "Cancer_Probability":
        oof_probabilities,

    "Fold":
        oof_fold
})


oof_df[
    "True_Label"
] = np.where(

    oof_df[
        "True_Class"
    ] == CANCER_CLASS,

    "Cancer",

    "Normal"
)


oof_df[
    "Predicted_Label"
] = np.where(

    oof_df[
        "Predicted_Class"
    ] == CANCER_CLASS,

    "Cancer",

    "Normal"
)


oof_df.to_csv(

    OOF_RESULTS_FILE,

    index=False
)


print(
    "\nOOF results saved:"
)

print(
    OOF_RESULTS_FILE
)


# ============================================================
# 23. SELECT CORRECTLY PREDICTED CANCER SAMPLES
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "SELECTING REPRESENTATIVE CANCER SAMPLE"
)

print(
    "=" * 75
)


correct_cancer_mask = (

    (
        oof_df[
            "True_Class"
        ]

        == CANCER_CLASS
    )

    &

    (
        oof_df[
            "Predicted_Class"
        ]

        == CANCER_CLASS
    )
)


candidate_df = (

    oof_df[
        correct_cancer_mask
    ]

    .copy()
)


print(
    "\nCorrectly predicted Cancer samples:"
)

print(
    len(candidate_df)
)


if candidate_df.empty:

    raise ValueError(

        "No correctly predicted Cancer "
        "samples were found in OOF predictions."
    )


# ============================================================
# 24. FIND SAMPLE CLOSEST TO 0.97
# ============================================================

candidate_df[
    "Distance_From_0.97"
] = np.abs(

    candidate_df[
        "Cancer_Probability"
    ]

    - TARGET_PROBABILITY
)


representative_row = (

    candidate_df

    .sort_values(
        [
            "Distance_From_0.97",

            "Cancer_Probability"
        ]
    )

    .iloc[0]
)


representative_index = int(
    representative_row[
        "Sample_Index"
    ]
)


representative_fold = int(
    representative_row[
        "Fold"
    ]
)


representative_probability = float(
    representative_row[
        "Cancer_Probability"
    ]
)


representative_prediction = int(
    representative_row[
        "Predicted_Class"
    ]
)


representative_true_class = int(
    representative_row[
        "True_Class"
    ]
)


print(
    "\nTarget probability:"
)

print(
    f"{TARGET_PROBABILITY:.2f}"
)


print(
    "\nSelected sample index:"
)

print(
    representative_index
)


print(
    "\nValidation fold:"
)

print(
    representative_fold
)


print(
    "\nActual OOF Cancer probability:"
)

print(
    f"{representative_probability:.4f}"
)


print(
    "\nDistance from 0.97:"
)

print(
    f"{abs(representative_probability - TARGET_PROBABILITY):.4f}"
)


# ============================================================
# 25. GET CORRESPONDING FOLD MODEL
# ============================================================

representative_model_info = (

    fold_models[
        representative_fold
    ]
)


representative_model = (

    representative_model_info[
        "model"
    ]
)


representative_train_idx = (

    representative_model_info[
        "train_idx"
    ]
)


representative_valid_idx = (

    representative_model_info[
        "valid_idx"
    ]
)


# Safety check
if representative_index not in (
    representative_valid_idx
):

    raise RuntimeError(

        "Representative sample is not "
        "inside its validation fold."
    )


# ============================================================
# 26. EXTRACT HELD-OUT SAMPLE
# ============================================================

representative_sample_raw = (

    X.iloc[
        representative_index
    ]

    .values
)


# ============================================================
# 27. PREPARE LIME TRAINING DATA
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "PREPARING LIME TRAINING DATA"
)

print(
    "=" * 75
)


lime_training_raw = (

    X.iloc[
        representative_train_idx
    ]

    .copy()
)


# IMPORTANT:
# Fit imputer ONLY on the training fold
lime_imputer = SimpleImputer(

    strategy="median"
)


lime_training_array = (

    lime_imputer.fit_transform(

        lime_training_raw
    )
)


lime_training_df = pd.DataFrame(

    lime_training_array,

    columns=resolved_genes
)


# Transform held-out sample
representative_sample_imputed = (

    lime_imputer.transform(

        pd.DataFrame(

            [
                representative_sample_raw
            ],

            columns=resolved_genes
        )
    )[0]
)


# ============================================================
# 28. LIME PREDICTION FUNCTION
# ============================================================

def lime_predict_proba(
    data
):

    data = np.asarray(
        data
    )


    data_df = pd.DataFrame(

        data,

        columns=resolved_genes
    )


    return (

        representative_model

        .predict_proba(
            data_df
        )
    )


# ============================================================
# 29. CREATE LIME EXPLAINER
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "CREATING LIME EXPLAINER"
)

print(
    "=" * 75
)


explainer = LimeTabularExplainer(

    training_data=
        lime_training_df.values,

    feature_names=
        resolved_genes,

    class_names=[
        "Normal",
        "Cancer"
    ],

    mode="classification",

    discretize_continuous=True,

    random_state=RANDOM_STATE
)


# ============================================================
# 30. RUN LIME
# ============================================================

print(
    "\nRunning LIME..."
)


explanation = (

    explainer.explain_instance(

        representative_sample_imputed,

        lime_predict_proba,

        labels=[
            CANCER_CLASS
        ],

        # ALL 13 GENES
        num_features=N_FINAL_GENES,

        num_samples=LIME_NUM_SAMPLES
    )
)


print(
    "LIME explanation completed."
)


# ============================================================
# 31. EXTRACT CANCER-CLASS LIME MAP
# ============================================================

lime_map = (
    explanation.as_map()
)


if CANCER_CLASS not in lime_map:

    raise ValueError(

        "Cancer-class LIME explanation "
        "was not generated."
    )


feature_weights = lime_map[
    CANCER_CLASS
]


# ============================================================
# 32. CONVERT LIME RESULT TO DICTIONARY
# ============================================================

lime_weight_dict = {

    feature_index:
        weight

    for feature_index, weight
    in feature_weights
}


# ============================================================
# 33. CREATE COMPLETE 13-GENE RESULT
# ============================================================

all_gene_rows = []


for feature_index in range(
    N_FINAL_GENES
):

    gene = resolved_genes[
        feature_index
    ]


    # Keep every gene.
    # If LIME does not explicitly return a feature,
    # assign zero contribution rather than removing it.

    weight = lime_weight_dict.get(

        feature_index,

        0.0
    )


    actual_expression_value = (

        representative_sample_raw[
            feature_index
        ]
    )


    lime_input_value = (

        representative_sample_imputed[
            feature_index
        ]
    )


    if weight > 0:

        support = "Cancer"

    elif weight < 0:

        support = "Normal"

    else:

        support = "Neutral"


    all_gene_rows.append({

        "Gene":
            gene,

        "Actual_Expression_Value":
            actual_expression_value,

        "LIME_Input_Value":
            lime_input_value,

        "LIME_Weight":
            weight,

        "Absolute_LIME_Weight":
            abs(weight),

        "Supports":
            support
    })


# ============================================================
# 34. FINAL LIME DATAFRAME
# ============================================================

lime_results = pd.DataFrame(
    all_gene_rows
)


# Sort by absolute LIME contribution
lime_results = (

    lime_results

    .sort_values(
        "Absolute_LIME_Weight",

        ascending=False
    )

    .reset_index(
        drop=True
    )
)


# ============================================================
# 35. SAVE LIME RESULTS
# ============================================================

lime_results.to_csv(

    LIME_RESULTS_FILE,

    index=False
)


print(
    "\nAll 13 LIME results saved:"
)

print(
    LIME_RESULTS_FILE
)


# ============================================================
# 36. PRINT ALL 13 RESULTS
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "ALL 13 FINAL GENES — LIME CONTRIBUTIONS"
)

print(
    "=" * 75
)


print(

    lime_results[
        [
            "Gene",

            "Actual_Expression_Value",

            "LIME_Weight",

            "Supports"
        ]
    ]

    .to_string(
        index=False
    )
)


# ============================================================
# 37. SAVE ALL 13 GENE VALUES
# ============================================================

all_gene_values = (

    lime_results[
        [
            "Gene",

            "Actual_Expression_Value",

            "LIME_Input_Value",

            "LIME_Weight",

            "Supports"
        ]
    ]

    .copy()
)


all_gene_values.to_csv(

    SAMPLE_FEATURE_FILE,

    index=False
)


# ============================================================
# 38. PREDICTION PROBABILITIES
# ============================================================

normal_probability = (

    1.0
    - representative_probability
)


# ============================================================
# 39. SAVE REPRESENTATIVE SAMPLE INFORMATION
# ============================================================

representative_output = pd.DataFrame({

    "Sample_Index": [
        representative_index
    ],

    "Validation_Fold": [
        representative_fold
    ],

    "True_Class": [
        "Cancer"
    ],

    "Predicted_Class": [
        "Cancer"
    ],

    "Normal_Probability": [
        normal_probability
    ],

    "Cancer_Probability": [
        representative_probability
    ],

    "Target_Probability_0.97": [
        TARGET_PROBABILITY
    ],

    "Absolute_Distance_From_0.97": [
        abs(
            representative_probability
            - TARGET_PROBABILITY
        )
    ]
})


representative_output.to_csv(

    REPRESENTATIVE_SAMPLE_FILE,

    index=False
)


# ============================================================
# 40. PREPARE PANEL A DATA
# ============================================================

# Sort from most negative to most positive.
# This places Normal-supporting genes on the left
# and Cancer-supporting genes on the right.

plot_df = (

    lime_results

    .sort_values(
        "LIME_Weight",

        ascending=True
    )

    .copy()
)


genes_plot = (

    plot_df[
        "Gene"
    ]

    .tolist()
)


weights_plot = (

    plot_df[
        "LIME_Weight"
    ]

    .values
)


# ============================================================
# 41. CREATE FIGURE
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "CREATING FIGURE 10"
)

print(
    "=" * 75
)


fig = plt.figure(

    figsize=(19, 11)
)


# ============================================================
# 42. PANEL A
# ============================================================

ax1 = fig.add_axes(

    [
        0.065,
        0.15,
        0.48,
        0.70
    ]
)


# Red = Cancer
# Green = Normal

bar_colors = [

    "red"

    if weight > 0

    else "green"

    for weight in weights_plot
]


bars = ax1.barh(

    genes_plot,

    weights_plot,

    color=bar_colors,

    edgecolor="black",

    linewidth=0.7,

    height=0.72
)


# ------------------------------------------------------------
# Zero reference line
# ------------------------------------------------------------

ax1.axvline(

    0,

    linewidth=1.2
)


# ------------------------------------------------------------
# X-axis limits
# ------------------------------------------------------------

min_weight = np.min(
    weights_plot
)

max_weight = np.max(
    weights_plot
)


weight_range = (
    max_weight
    - min_weight
)


if weight_range == 0:

    weight_range = 1.0


ax1.set_xlim(

    min_weight
    - weight_range * 0.18,

    max_weight
    + weight_range * 0.15
)


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

ax1.set_xlabel(

    "LIME Contribution",

    fontsize=13,

    fontweight="bold"
)


ax1.set_ylabel(

    "Genes",

    fontsize=13,

    fontweight="bold"
)


ax1.set_title(

    "LIME Explanation "
    "(Red = Cancer, Green = Normal)",

    fontsize=14,

    fontweight="bold",

    pad=10
)


ax1.tick_params(

    axis="both",

    labelsize=10
)


# ============================================================
# 43. ADD LIME VALUES
# ============================================================

# IMPORTANT:
# Negative values are placed INSIDE the negative bar,
# preventing overlap with the gene labels.

for y_pos, weight in enumerate(
    weights_plot
):

    if weight > 0:

        ax1.text(

            weight
            + weight_range * 0.015,

            y_pos,

            f"{weight:.4f}",

            va="center",

            ha="left",

            fontsize=9
        )

    elif weight < 0:

        ax1.text(

            weight
            + weight_range * 0.015,

            y_pos,

            f"{weight:.4f}",

            va="center",

            ha="left",

            fontsize=9
        )

    else:

        ax1.text(

            weight
            + weight_range * 0.015,

            y_pos,

            "0.0000",

            va="center",

            ha="left",

            fontsize=9
        )


ax1.grid(

    axis="x",

    linestyle="--",

    alpha=0.3
)


# ============================================================
# 44. PANEL B — PROBABILITY
# ============================================================

ax2 = fig.add_axes(

    [
        0.59,
        0.61,
        0.35,
        0.24
    ]
)


probability_labels = [

    "Cancer",

    "Normal"
]


probability_values = [

    representative_probability,

    normal_probability
]


probability_colors = [

    "orange",

    "steelblue"
]


probability_bars = ax2.barh(

    probability_labels,

    probability_values,

    color=probability_colors,

    edgecolor="black",

    linewidth=0.7,

    height=0.68
)


ax2.set_xlim(

    0,

    1.05
)


ax2.set_xlabel(

    "Prediction Probability",

    fontsize=11,

    fontweight="bold"
)


ax2.set_title(

    "Prediction Probabilities",

    fontsize=13,

    fontweight="bold",

    pad=8
)


ax2.tick_params(

    labelsize=10
)


# ============================================================
# 45. PROBABILITY VALUES
# ============================================================

for bar, value in zip(

    probability_bars,

    probability_values

):

    ax2.text(

        value + 0.015,

        bar.get_y()
        + bar.get_height() / 2,

        f"{value:.2f}",

        va="center",

        fontsize=11,

        fontweight="bold"
    )


ax2.grid(

    axis="x",

    linestyle="--",

    alpha=0.3
)


# ============================================================
# 46. PANEL B — ALL 13 GENE VALUES TABLE
# ============================================================

ax3 = fig.add_axes(

    [
        0.59,
        0.12,
        0.35,
        0.40
    ]
)


ax3.axis(
    "off"
)


# All 13 genes
table_data = []


for _, row in lime_results.iterrows():

    table_data.append(

        [

            row["Gene"],

            f"{row['Actual_Expression_Value']:.2f}"

        ]
    )


table = ax3.table(

    cellText=table_data,

    colLabels=[

        "Feature",

        "Value"

    ],

    loc="center",

    cellLoc="center",

    colLoc="center",

    colWidths=[0.55, 0.35]
)


table.auto_set_font_size(
    False
)


table.set_fontsize(
    9
)


# Scale vertically for all 13 rows
table.scale(

    1.0,

    1.28
)


# ============================================================
# 47. TABLE BORDER / HEADER FORMATTING
# ============================================================

for (

    row,

    col

), cell in table.get_celld().items():

    cell.set_edgecolor(
        "black"
    )

    cell.set_linewidth(
        0.6
    )


    if row == 0:

        cell.set_text_props(

            fontweight="bold"
        )




# ============================================================
# 49. PANEL LABEL A
# ============================================================

fig.text(

    0.04,

    0.895,

    "A",

    fontsize=20,

    fontweight="bold"
)


# ============================================================
# 50. PANEL LABEL B
# ============================================================

fig.text(

    0.565,

    0.895,

    "B",

    fontsize=20,

    fontweight="bold"
)



# ============================================================
# 52. SAVE PNG
# ============================================================

plt.savefig(

    FIGURE_PNG,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"
)


# ============================================================
# 53. SAVE PDF
# ============================================================

plt.savefig(

    FIGURE_PDF,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"
)


# ============================================================
# 54. DISPLAY
# ============================================================

plt.show()


# ============================================================
# 55. FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "FIGURE 10 COMPLETED"
)

print(
    "=" * 75
)


print(
    "\nNumber of genes displayed in Panel A:"
)

print(
    len(plot_df)
)


print(
    "\nNumber of genes displayed in Feature-Value table:"
)

print(
    len(lime_results)
)


print(
    "\nRepresentative sample index:"
)

print(
    representative_index
)


print(
    "\nRepresentative validation fold:"
)

print(
    representative_fold
)


print(
    "\nTrue class:"
)

print(
    "Cancer"
)


print(
    "\nPredicted class:"
)

print(
    "Cancer"
)


print(
    "\nActual OOF Cancer probability:"
)

print(
    f"{representative_probability:.4f}"
)


print(
    "\nActual OOF Normal probability:"
)

print(
    f"{normal_probability:.4f}"
)


print(
    "\nDistance from 0.97:"
)

print(
    f"{abs(representative_probability - TARGET_PROBABILITY):.4f}"
)


print(
    "\nFigure PNG:"
)

print(
    FIGURE_PNG
)


print(
    "\nFigure PDF:"
)

print(
    FIGURE_PDF
)


print(
    "\nOOF predictions:"
)

print(
    OOF_RESULTS_FILE
)


print(
    "\nAll 13 LIME contributions:"
)

print(
    LIME_RESULTS_FILE
)


print(
    "\nAll 13 gene values:"
)

print(
    SAMPLE_FEATURE_FILE
)


print(
    "\nRepresentative sample information:"
)

print(
    REPRESENTATIVE_SAMPLE_FILE
)


print(
    "\n" + "=" * 75
)

print(
    "DONE"
)

print(
    "=" * 75
)