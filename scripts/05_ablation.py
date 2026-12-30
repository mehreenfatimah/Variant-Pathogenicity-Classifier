"""
05_ablation.py

Ablation: how much of the model's performance comes from ClinVar's own
classification metadata (ReviewStars, NumberSubmitters) rather than from
anything biological about the variant?

ReviewStars and NumberSubmitters describe how ClinVar's curation process
treated a variant (how many labs reviewed it, how much consensus there
was) -- not the variant's biology. The existing feature-importance ranking
(results/feature_importance.csv / feature_importance.png) shows these are
the two most important Random Forest features. A model that leans on them
is partly learning "this variant has been reviewed a lot" as a proxy for
"this variant is pathogenic", which will not help on a brand-new variant
that nobody has reviewed yet (ReviewStars=0, NumberSubmitters=1 for nearly
every such variant).

This script:
  1. Loads the EXACT SAME train/test splits used everywhere else in this
     repo (data/train_split.csv, data/test_split.csv) -- no resampling,
     no reshuffling.
  2. Retrains Logistic Regression and Random Forest with the identical
     hyperparameters used in 03_train_models.py, but on a reduced feature
     set that drops ReviewStars and NumberSubmitters, leaving five
     biology-adjacent features: Type, Chromosome, OriginSimple, GeneFreq,
     VariantLength.
  3. Evaluates both the full-feature models (loaded from models/, i.e.
     the exact same artifacts 04_evaluate.py scores) and the newly
     trained biology-only models on the same held-out test split, with
     the same metrics 04_evaluate.py reports: precision, recall, F1,
     ROC-AUC, PR-AUC, confusion matrix.
  4. Writes a side-by-side comparison to results/ablation_metrics.json
     and a comparison figure to results/ablation_comparison.png.

No hyperparameter tuning is done on the biology-only models beyond what
03_train_models.py already used for the full models. The point of this
script is to measure the gap, not to close it.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              accuracy_score, classification_report)

BASE = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")

RANDOM_STATE = 42

# Full feature set, exactly as in 03_train_models.py / 04_evaluate.py
CAT_FEATURES_FULL = ['Type', 'Chromosome', 'OriginSimple']
NUM_FEATURES_FULL = ['ReviewStars', 'NumberSubmitters', 'VariantLength', 'GeneFreq']

# Biology-only feature set: drop the two classification-metadata features
CAT_FEATURES_BIO = ['Type', 'Chromosome', 'OriginSimple']
NUM_FEATURES_BIO = ['VariantLength', 'GeneFreq']

DROPPED_FEATURES = ['ReviewStars', 'NumberSubmitters']


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    return dict(
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        f1=f1_score(y_test, y_pred),
        roc_auc=roc_auc_score(y_test, y_proba),
        pr_auc=average_precision_score(y_test, y_proba),
        confusion_matrix=cm.tolist(),
    ), y_proba


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_split.csv"), dtype={'Chromosome': str})
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_split.csv"), dtype={'Chromosome': str})
    print("Train:", train_df.shape, "Test:", test_df.shape)

    y_train = train_df['label'].values
    y_test = test_df['label'].values

    # --- Full-feature models: use the ALREADY-TRAINED artifacts from models/,
    # the same ones 04_evaluate.py scores, so the "full" column of this
    # comparison is identical to results/metrics.json.
    X_test_full = test_df[CAT_FEATURES_FULL + NUM_FEATURES_FULL]
    logreg_full = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    rf_full = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))

    full_results = {}
    full_probs = {}
    for name, model in [('LogisticRegression', logreg_full), ('RandomForest', rf_full)]:
        full_results[name], full_probs[name] = evaluate(model, X_test_full, y_test)

    # --- Biology-only models: retrain from scratch on the reduced feature
    # set, same hyperparameters as 03_train_models.py, same train/test split.
    X_train_bio = train_df[CAT_FEATURES_BIO + NUM_FEATURES_BIO]
    X_test_bio = test_df[CAT_FEATURES_BIO + NUM_FEATURES_BIO]

    preprocess_bio = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_FEATURES_BIO),
        ('num', StandardScaler(), NUM_FEATURES_BIO),
    ])

    logreg_bio = Pipeline([
        ('prep', preprocess_bio),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)),
    ])
    logreg_bio.fit(X_train_bio, y_train)
    print("Biology-only logistic regression trained.")

    rf_bio = Pipeline([
        ('prep', preprocess_bio),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                        class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)),
    ])
    rf_bio.fit(X_train_bio, y_train)
    print("Biology-only random forest trained.")

    bio_results = {}
    bio_probs = {}
    for name, model in [('LogisticRegression', logreg_bio), ('RandomForest', rf_bio)]:
        bio_results[name], bio_probs[name] = evaluate(model, X_test_bio, y_test)

    joblib.dump(logreg_bio, os.path.join(MODELS_DIR, "logistic_regression_biology_only.joblib"))
    joblib.dump(rf_bio, os.path.join(MODELS_DIR, "random_forest_biology_only.joblib"))

    # --- Side-by-side comparison ---
    comparison = {}
    for name in ['LogisticRegression', 'RandomForest']:
        full_m, bio_m = full_results[name], bio_results[name]
        drop = {}
        for metric in ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'accuracy']:
            abs_drop = full_m[metric] - bio_m[metric]
            rel_drop = abs_drop / full_m[metric] if full_m[metric] else float('nan')
            drop[metric] = dict(full=full_m[metric], biology_only=bio_m[metric],
                                 absolute_drop=abs_drop, relative_drop_pct=rel_drop * 100)
        comparison[name] = dict(
            full_features=full_m,
            biology_only_features=bio_m,
            drop=drop,
        )
        print(f"\n=== {name} ===")
        print("Full features:   ", json.dumps(full_m, indent=2))
        print("Biology-only:    ", json.dumps(bio_m, indent=2))
        print(classification_report(y_test, rf_bio.predict(X_test_bio) if name == 'RandomForest'
                                     else logreg_bio.predict(X_test_bio),
                                     target_names=['Benign', 'Pathogenic']))

    output = dict(
        description=("Ablation comparing models trained on the full 7-feature set "
                      "against models trained with ReviewStars and NumberSubmitters "
                      "(ClinVar classification-process metadata) removed, leaving 5 "
                      "biology-adjacent features: Type, Chromosome, OriginSimple, "
                      "GeneFreq, VariantLength."),
        dropped_features=DROPPED_FEATURES,
        full_feature_set=CAT_FEATURES_FULL + NUM_FEATURES_FULL,
        biology_only_feature_set=CAT_FEATURES_BIO + NUM_FEATURES_BIO,
        n_test=len(y_test),
        results=comparison,
    )
    with open(os.path.join(RESULTS_DIR, "ablation_metrics.json"), "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved results/ablation_metrics.json")

    # --- Comparison figure: grouped bar chart of the key metrics ---
    metrics_to_plot = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True, sharey=True)
    for ax, name in zip(axes, ['LogisticRegression', 'RandomForest']):
        full_vals = [full_results[name][m] for m in metrics_to_plot]
        bio_vals = [bio_results[name][m] for m in metrics_to_plot]
        x = np.arange(len(metrics_to_plot))
        width = 0.35
        ax.bar(x - width / 2, full_vals, width, label='Full (7 features)', color='#2b6cb0')
        ax.bar(x + width / 2, bio_vals, width, label='Biology-only (5 features)', color='#e07a3f')
        ax.set_xticks(x)
        ax.set_xticklabels(['Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC'], rotation=20)
        ax.set_ylim(0, 1)
        ax.set_title(name)
        for i, (fv, bv) in enumerate(zip(full_vals, bio_vals)):
            ax.text(i - width / 2, fv + 0.015, f"{fv:.2f}", ha='center', fontsize=7)
            ax.text(i + width / 2, bv + 0.015, f"{bv:.2f}", ha='center', fontsize=7)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(f"Ablation: dropping ReviewStars + NumberSubmitters (test n={len(y_test):,})",
                 fontsize=11)
    fig.savefig(os.path.join(RESULTS_DIR, "ablation_comparison.png"), dpi=400, bbox_inches='tight')
    plt.close(fig)
    print("Saved results/ablation_comparison.png")


if __name__ == "__main__":
    main()
