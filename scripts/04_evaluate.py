"""
04_evaluate.py

Loads the trained models and the held-out test split, and reports
precision, recall, F1, ROC-AUC, PR-AUC (average precision) and the
confusion matrix for each model -- NOT just accuracy, because pathogenic
variants are a small minority class (~10%) and a model that always
predicts "benign" would score ~90% accuracy while being useless.

Also saves:
  - results/metrics.json
  - results/confusion_matrices.png
  - results/roc_pr_curves.png
  - results/feature_importance.png / .csv (Random Forest)
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, precision_score,
                              recall_score, f1_score, roc_auc_score, average_precision_score,
                              accuracy_score, roc_curve, precision_recall_curve)

BASE = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")

CAT_FEATURES = ['Type', 'Chromosome', 'OriginSimple']
NUM_FEATURES = ['ReviewStars', 'NumberSubmitters', 'VariantLength', 'GeneFreq']


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_split.csv"), dtype={'Chromosome': str})
    X_test = test_df[CAT_FEATURES + NUM_FEATURES]
    y_test = test_df['label'].values

    logreg = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))

    results = {}
    probs = {}
    for name, model in [('LogisticRegression', logreg), ('RandomForest', rf)]:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        probs[name] = y_proba
        cm = confusion_matrix(y_test, y_pred)
        results[name] = dict(
            accuracy=accuracy_score(y_test, y_pred),
            precision=precision_score(y_test, y_pred),
            recall=recall_score(y_test, y_pred),
            f1=f1_score(y_test, y_pred),
            roc_auc=roc_auc_score(y_test, y_proba),
            pr_auc=average_precision_score(y_test, y_proba),
            confusion_matrix=cm.tolist(),
        )
        print(f"=== {name} ===")
        print(json.dumps(results[name], indent=2))
        print(classification_report(y_test, y_pred, target_names=['Benign', 'Pathogenic']))

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # --- confusion matrices ---
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    for ax, (name, r) in zip(axes, results.items()):
        cm = np.array(r['confusion_matrix'])
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Benign', 'Pathogenic']); ax.set_yticklabels(['Benign', 'Pathogenic'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(name)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]:,}", ha='center', va='center',
                         color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=9)
    fig.suptitle(f"Confusion matrices on held-out test set (n={len(y_test):,})", fontsize=11)
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=400, bbox_inches='tight')
    plt.close(fig)

    # --- ROC / PR curves ---
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    ax = axes[0]
    for name in results:
        fpr, tpr, _ = roc_curve(y_test, probs[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle='--', color='grey', linewidth=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curve")
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    ax = axes[1]
    baseline = y_test.mean()
    for name in results:
        prec, rec, _ = precision_recall_curve(y_test, probs[name])
        ax.plot(rec, prec, label=f"{name} (AP={results[name]['pr_auc']:.3f})")
    ax.axhline(baseline, linestyle='--', color='grey', linewidth=1, label=f"Chance (prevalence={baseline:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curve")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(f"ROC and precision-recall curves (held-out test set, n={len(y_test):,})", fontsize=11)
    fig.savefig(os.path.join(RESULTS_DIR, "roc_pr_curves.png"), dpi=400, bbox_inches='tight')
    plt.close(fig)

    # --- feature importance (RF) ---
    ohe = rf.named_steps['prep'].named_transformers_['cat']
    cat_names = list(ohe.get_feature_names_out(CAT_FEATURES))
    all_names = cat_names + NUM_FEATURES
    imp_df = pd.DataFrame({'feature': all_names,
                            'importance': rf.named_steps['clf'].feature_importances_}
                           ).sort_values('importance', ascending=False)
    imp_df.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"), index=False)

    top = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
    ax.barh(top['feature'], top['importance'], color='#2b6cb0')
    ax.set_xlabel("Gini importance"); ax.set_title("Random forest: top 12 feature importances")
    fig.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=400, bbox_inches='tight')
    plt.close(fig)

    print("Saved metrics.json, confusion_matrices.png, roc_pr_curves.png, feature_importance.png/.csv to results/")


if __name__ == "__main__":
    main()
