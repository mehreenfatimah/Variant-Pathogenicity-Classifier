![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)
![Data](https://img.shields.io/badge/data-ClinVar-green.svg)

# Variant Pathogenicity Classifier

A supervised machine-learning classifier that predicts whether a human genetic
variant is **benign** or **pathogenic**, trained on real, publicly labeled
ClinVar data. This project is the "functional variant annotation and
downstream machine-learning analysis" extension planned in the README of
[End-to-End-Genomic-Variant-Calling-Workflow](#), the variant-calling
pipeline (BWA + samtools + bcftools, SRA accession ERR14666789, GRCh37) this
project follows on from. It is a separate, standalone project: it does not
call variants itself, it classifies *already-known* ClinVar variants, and in
principle its model could later be applied to novel variants called by that
pipeline (see "Honest limitations" for why that step is not trivial).

## What this does

1. Downloads NCBI's ClinVar `variant_summary.txt.gz` release (all germline
   variant classifications ClinVar has ever recorded, tab-delimited).
2. Filters to the GRCh37 assembly (matching the upstream pipeline's reference
   genome) and to variants with an unambiguous binary classification
   (`ClinSigSimple` 0 = benign, 1 = pathogenic), dropping "conflicting",
   "uncertain significance", and similar labels.
3. Engineers seven features per variant: variant type, chromosome, origin
   (germline/somatic/unknown), a gene-frequency encoding, ClinVar's own 0-4
   star review-confidence rating, number of submitters, and variant length.
4. Trains two plain scikit-learn classifiers (logistic regression and random
   forest, both with `class_weight="balanced"`) on a stratified 600,000-variant
   subsample of the cleaned data (480k train / 120k test).
5. Evaluates both models on precision, recall, F1, ROC-AUC and PR-AUC (not
   just accuracy, see "Why not just accuracy" below), with confusion matrices
   and curves.

## Results

Evaluated on a held-out, stratified test set of 120,000 variants (11,900 of
them pathogenic, i.e. the real-world ClinVar prevalence of ~9.9%):

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.847 | 0.843 |
| Precision (pathogenic) | 0.348 | 0.353 |
| Recall (pathogenic) | 0.621 | 0.700 |
| F1 (pathogenic) | 0.446 | 0.470 |
| ROC-AUC | 0.827 | 0.857 |
| PR-AUC (average precision) | 0.462 | 0.539 |

Confusion matrix, Random Forest (120,000 test variants):

|  | Predicted Benign | Predicted Pathogenic |
|---|---|---|
| **Actual Benign** | 92,847 | 15,253 |
| **Actual Pathogenic** | 3,567 | 8,333 |

See `results/confusion_matrices.png`, `results/roc_pr_curves.png` and
`results/feature_importance.png` for the full picture, and
`results/metrics.json` for the exact numbers behind this table.

**Random Forest is the better model here** (higher ROC-AUC, PR-AUC and
recall for a similar precision), largely because it captures non-linear
interactions between variant type, review confidence and gene frequency that
the logistic model cannot.

### Why not just accuracy

Pathogenic variants are a small minority (~10%) of labeled ClinVar records. A
trivial classifier that predicts "benign" for everything would score **90.1%
accuracy** while catching zero pathogenic variants — useless for the actual
task. That is why this project reports precision, recall, F1, a confusion
matrix, and PR-AUC (which, unlike ROC-AUC, is sensitive to class imbalance)
instead of leading with accuracy.

### What the model actually learned

The Random Forest's feature importances (`results/feature_importance.png`)
show that **the two most informative features are ClinVar metadata about
how a variant was classified, not features that describe the variant's
biology**: `NumberSubmitters` and `ReviewStars` together account for a
large share of the model's decisions, alongside variant type (SNV vs.
deletion) and gene-level frequency. This is an important caveat, not just a
footnote — see the next section.

# Ablation: how much of the performance is classification metadata?

The feature-importance plot above shows `NumberSubmitters` and `ReviewStars`
as the two most important Random Forest features. Both describe ClinVar's
*curation process* for a variant — how many labs submitted a classification
and how much consensus/review it received — not anything about the
variant's own biology. A model leaning on them is partly learning "this
variant has already been reviewed a lot," which is a real, exploitable
pattern in ClinVar today but is **not available for a brand-new variant
nobody has classified yet** (such a variant would show up with
`NumberSubmitters = 1` and `ReviewStars = 0` at best). That gap between
"fits ClinVar's archive" and "generalizes to an unreviewed variant" was
flagged as a caveat but never measured — this section measures it.

**Setup.** Both models were retrained from scratch on the exact same
train/test split already in `data/` (480k train / 120k test, same random
seed, same hyperparameters as `03_train_models.py`), with `NumberSubmitters`
and `ReviewStars` dropped, leaving five biology-adjacent features: `Type`,
`Chromosome`, `OriginSimple`, `GeneFreq`, `VariantLength`. No tuning was done
on the reduced models — the gap below is the raw effect of removing the two
features, not a best-case comparison.

| Metric | LogReg (full) | LogReg (biology-only) | Δ | RF (full) | RF (biology-only) | Δ |
|---|---|---|---|---|---|---|
| ROC-AUC | 0.827 | 0.796 | **−0.031 (−3.7%)** | 0.857 | 0.824 | **−0.034 (−3.9%)** |
| PR-AUC | 0.462 | 0.461 | −0.001 (−0.3%) | 0.539 | 0.502 | **−0.037 (−6.8%)** |
| Recall (pathogenic) | 0.621 | 0.572 | −0.049 (−7.9%) | 0.700 | 0.522 | **−0.179 (−25.5%)** |
| Precision (pathogenic) | 0.348 | 0.333 | −0.015 (−4.2%) | 0.353 | 0.471 | +0.118 (+33.2%) |
| F1 (pathogenic) | 0.446 | 0.421 | −0.025 (−5.6%) | 0.470 | 0.495 | +0.025 (+5.4%) |
| Accuracy | 0.847 | 0.844 | −0.003 (−0.3%) | 0.843 | 0.894 | +0.051 (+6.1%) |

See `results/ablation_metrics.json` for the full numbers (including both
confusion matrices) and `results/ablation_comparison.png` for a side-by-side
chart.

**Reading this honestly.** ROC-AUC and PR-AUC are threshold-independent and
the cleanest summary of how well each model ranks pathogenic variants above
benign ones; both drop for both models when the two metadata features are
removed, confirming they were doing genuine discriminative work — a
**3.7-3.9% relative drop in ROC-AUC** for both models, and a **6.8% relative
drop in PR-AUC** for Random Forest specifically (PR-AUC barely moves for
Logistic Regression, whose weaker, linear fit was never leaning on these two
features as heavily as the Random Forest's splits were).

Precision, recall, F1 and accuracy are threshold-dependent, and the full and
biology-only Random Forest models land on genuinely different operating
points, not just a scaled-down version of the same classifier. Removing
`ReviewStars`/`NumberSubmitters` costs Random Forest **25.5% of its recall**
on pathogenic variants — the single largest effect in this table — while its
precision, F1 and accuracy all go *up*. In other words, the full model (with
classification metadata) is tuned toward flagging more pathogenic variants,
including more false positives, than the biology-only model is; the
biology-only model is more conservative and "looks" better on accuracy/F1
partly because pathogenic variants are only ~10% of the test set, where
correctly leaving more variants as "benign" inflates several metrics for
free (see "Why not just accuracy" above). The ROC-AUC/PR-AUC drop is the more
trustworthy signal of how much actual separating power came from
classification metadata rather than variant biology, and it is consistently
negative for both models.

**Bottom line:** a meaningful share of this classifier's performance —
on the order of a 4-7% relative drop in the threshold-independent
discrimination metrics (ROC-AUC, PR-AUC), and over a quarter of Random
Forest's recall — comes from ClinVar's own review metadata rather than from
the variant's biology. That confirms the caveat above: this model, as
trained, should not be expected to perform at its reported numbers on a
genuinely novel, unreviewed variant, and the biology-only numbers in this
table are a more realistic estimate of that scenario (with the caveat that
even `GeneFreq` is itself computed from ClinVar submission counts per gene,
so some ClinVar-ascertainment signal likely remains in the "biology-only"
model too).


## limitations

This is a learning/portfolio project, built to demonstrate a real,
reproducible ML pipeline on real biological data. It is **not** a clinical or
research-grade pathogenicity predictor, and should not be used to inform any
real decision about a variant, a diagnosis, or a patient. Specifically:

- **Not a clinical diagnostic tool.** Real clinical variant interpretation
  (ACMG/AMP guidelines) weighs functional studies, segregation data,
  population frequency, computational predictors (SIFT, PolyPhen, CADD,
  REVEL, AlphaMissense...), and expert review. This project uses none of
  those; it only uses metadata ClinVar itself records about each submission.
- **Label-adjacent features leak classification process, not biology.**
  `NumberSubmitters` and `ReviewStars` are proxies for how much attention and
  consensus a variant's classification received — not biological properties
  of the variant. A model that leans on them is partly learning "variants
  that many labs have scrutinized tend to get clearer labels," which is a
  real signal in the data but does not generalize to a brand-new variant
  nobody has reviewed yet. This is disclosed, not hidden: it is the single
  biggest caveat for anyone reusing this model.
  Quantified in the ablation section above: removing both features drops ROC-AUC
by ~4% for both models and Random Forest recall by 25.5% (0.700 → 0.522).
- **No allele frequency feature**, despite it being requested as a candidate
  feature. ClinVar's `variant_summary.txt.gz` export does not include
  population allele frequency (e.g. gnomAD AF); that would require a
  separate join against gnomAD by genomic position, which was out of scope
  here. This is a real, meaningful feature pathogenicity classifiers normally
  use (rare variants are more likely pathogenic), and its absence is a
  genuine weakness of this feature set, not a trivial oversight.
- **No true functional consequence annotation.** "Variant type" here means
  ClinVar's coarse `Type` field (SNV / deletion / insertion / ...), not
  molecular consequence (missense / nonsense / synonymous / frameshift /
  splice-site). Getting real consequence annotation would require running a
  tool like Ensembl VEP or snpEff against the reference genome — a natural
  next step that would likely improve the model substantially, and the most
  direct way to connect this project back to the upstream variant-calling
  pipeline's VCF output.
- **Dataset bias.** ClinVar is a voluntary submission database, dominated by
  variants in well-studied, clinically actionable genes (e.g. this dataset
  alone has tens of thousands of records in genes like *BRCA1*/*BRCA2*).
  Genes and variant classes with fewer clinical submissions are
  underrepresented, so performance on obscure genes is almost certainly
  worse than the aggregate numbers above suggest.
- **Precision for the pathogenic class is low (~0.35).** Roughly two-thirds
  of variants the model flags as "pathogenic" are not. This reflects the
  genuine difficulty of the task with this feature set, not a tuning
  mistake, and is why these numbers are reported honestly rather than
  rounded up or hidden behind an accuracy figure.
- **Subsampled for tractability.** Models were trained on a 600,000-variant
  stratified subsample of the ~4.46 million GRCh37 benign/pathogenic
  ClinVar records, to keep training and evaluation fast on commodity
  hardware. The full dataset would very likely shift the numbers slightly
  but the qualitative conclusions (imbalance, feature reliance, "not a
  diagnostic tool") would not change.

  ## Pipeline

```mermaid
flowchart TD
    A[01_download_clinvar.py<br/>fetch variant_summary.txt.gz] --> B[02_clean_and_featurize.py<br/>filter GRCh37 + binary labels<br/>engineer 7 features]
    B --> C[03_train_models.py<br/>logistic regression + random forest<br/>480k train / 120k test]
    C --> D[04_evaluate.py<br/>precision, recall, F1<br/>ROC-AUC, PR-AUC, confusion matrices]
    D --> E[results/<br/>metrics.json + figures]
```

## Repository layout

```
variant-pathogenicity-classifier/
├── README.md
├── requirements.txt
├── scripts/
│   ├── 01_download_clinvar.py      # fetch ClinVar variant_summary.txt.gz
│   ├── 02_clean_and_featurize.py   # filter, clean, engineer features
│   ├── 03_train_models.py          # train logistic regression + random forest
│   └── 04_evaluate.py              # evaluate + generate all figures/metrics
├── data/
│   ├── train_split.csv             # the exact 480k-row training split used
│   └── test_split.csv              # the exact 120k-row held-out test split used
├── models/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
└── results/
    ├── metrics.json
    ├── confusion_matrices.png
    ├── roc_pr_curves.png
    ├── feature_importance.png
    └── feature_importance.csv
```

`data/variant_summary.txt.gz` and the full cleaned ~4.46M-row table are not
checked in (the raw file alone is ~460 MB); run `01_download_clinvar.py` and
`02_clean_and_featurize.py` to regenerate them from scratch. The exact
train/test split actually used to produce the results above **is** included,
so `04_evaluate.py` reproduces the reported numbers exactly without
re-downloading anything.

## Reproducing the results

```bash
pip install -r requirements.txt

python scripts/01_download_clinvar.py       # ~460 MB download, ~1 min
python scripts/02_clean_and_featurize.py    # filters to GRCh37 + binary labels
python scripts/03_train_models.py           # trains both models (~1-2 min)
python scripts/04_evaluate.py               # prints metrics, writes results/
```

If you only want to re-evaluate the already-trained models in `models/` on
the included `data/test_split.csv` (skipping the ~460 MB download entirely),
just run `python scripts/04_evaluate.py`.

## Data source

ClinVar `variant_summary.txt.gz`, NCBI, accessed 2026-12-30:
<https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz>

## License / disclaimer

Built for educational purposes as part of a final-year BS Bioinformatics
project. Not peer-reviewed, not validated against a clinical gold standard
beyond ClinVar's own labels, and not intended for use in any clinical,
diagnostic, or research decision-making context.
#
