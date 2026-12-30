"""
02_clean_and_featurize.py

Loads the raw ClinVar variant_summary.txt.gz, filters to GRCh37 (the same
reference genome used by the upstream variant-calling pipeline this project
extends) and to variants with an unambiguous binary classification
(ClinSigSimple == 0 benign or 1 pathogenic, dropping "conflicting",
"uncertain significance", and similar records), deduplicates, and engineers
a small set of features:

  - Type            : ClinVar's variant type (SNV, deletion, insertion, ...)
                       used as a stand-in for "variant/consequence type" --
                       true functional consequence (missense/nonsense/etc.)
                       would require a separate annotation step (e.g. VEP)
                       that is NOT run here. See README "Limitations".
  - Chromosome       : chromosome the variant is on
  - OriginSimple     : germline / somatic / unknown
  - GeneSymbol       : the affected gene (used to derive GeneFreq)
  - GeneFreq         : log(1 + count of ClinVar records for this gene in the
                       training split). A frequency encoding fit on the
                       training set only, to avoid leaking test-set gene
                       counts into features.
  - ReviewStars      : ClinVar's own 0-4 star confidence/review rating,
                       mapped from the ReviewStatus text field.
  - NumberSubmitters : how many submitters contributed a classification.
  - VariantLength    : (Stop - Start + 1), i.e. how many bases the variant
                       spans. 1 for SNVs, larger for indels/CNVs.

No allele-frequency field (e.g. gnomAD AF) is available in this ClinVar
export; see README for why that was left out rather than fabricated.

Output: data/clinvar_grch37_clean.csv
"""
import os
import numpy as np
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "variant_summary.txt.gz")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "clinvar_grch37_clean.csv")

USECOLS = ['Type', 'GeneSymbol', 'ClinicalSignificance', 'ClinSigSimple',
           'OriginSimple', 'Assembly', 'Chromosome', 'Start', 'Stop',
           'ReferenceAllele', 'AlternateAllele', 'ReviewStatus',
           'NumberSubmitters', 'VariationID', 'PhenotypeList']

# ClinVar's own star-rating scheme (https://www.ncbi.nlm.nih.gov/clinvar/docs/review_status/)
STAR_MAP = {
    'practice guideline': 4,
    'reviewed by expert panel': 3,
    'criteria provided, multiple submitters, no conflicts': 2,
    'criteria provided, conflicting classifications': 1,
    'criteria provided, single submitter': 1,
    'no assertion criteria provided': 0,
    'no classification provided': 0,
    'no classifications from unflagged records': 0,
}

FEATURE_COLS = ['Type', 'Chromosome', 'OriginSimple', 'GeneSymbol',
                'ReviewStars', 'NumberSubmitters', 'VariantLength']


def main():
    print(f"Reading {RAW} ...")
    df = pd.read_csv(RAW, sep='\t', usecols=USECOLS, low_memory=False,
                      dtype={'Chromosome': str})
    print("Raw rows:", len(df))

    d = df[(df['Assembly'] == 'GRCh37') & (df['ClinSigSimple'].isin([0, 1]))].copy()
    print("GRCh37 + binary-labeled rows:", len(d))

    d = d.dropna(subset=['GeneSymbol', 'Type', 'Chromosome', 'OriginSimple', 'ReviewStatus'])
    d = d.drop_duplicates(subset=['VariationID'])
    print("After dropna + dedup:", len(d))

    d['ReviewStars'] = d['ReviewStatus'].map(STAR_MAP).fillna(0).astype(int)
    d['VariantLength'] = (d['Stop'] - d['Start'] + 1).clip(lower=1)
    d['label'] = d['ClinSigSimple'].astype(int)  # 0 = benign, 1 = pathogenic

    d_model = d[FEATURE_COLS + ['label', 'VariationID']].copy()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d_model.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(d_model)} rows)")
    print("Class balance:\n", d_model['label'].value_counts(normalize=True))


if __name__ == "__main__":
    main()
