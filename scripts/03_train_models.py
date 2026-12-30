"""
03_train_models.py

Loads the cleaned ClinVar feature table, draws a stratified subsample
(default 600,000 rows -- the full cleaned table has ~4.46M rows; the
subsample is used purely for tractable training/evaluation time on a
laptop and keeps tens of thousands of pathogenic examples), splits into
train/test (80/20, stratified), fits a gene-frequency encoding on the
TRAINING split only (to avoid leaking test-set information), and trains:

  1. Logistic Regression (class_weight='balanced')
  2. Random Forest       (class_weight='balanced', 200 trees, max_depth=12)

Both are plain scikit-learn models -- nothing exotic, as requested.
Models and the train/test split are saved for 04_evaluate.py.
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "clinvar_grch37_clean.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
SPLIT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

SAMPLE_N = 600_000
RANDOM_STATE = 42

CAT_FEATURES = ['Type', 'Chromosome', 'OriginSimple']
NUM_FEATURES = ['ReviewStars', 'NumberSubmitters', 'VariantLength', 'GeneFreq']


def main():
    np.random.seed(RANDOM_STATE)
    d_model = pd.read_csv(DATA, dtype={'Chromosome': str})
    print("Loaded", d_model.shape)

    sample_idx, _ = train_test_split(
        d_model.index, train_size=min(SAMPLE_N, len(d_model)),
        stratify=d_model['label'], random_state=RANDOM_STATE)
    d_sample = d_model.loc[sample_idx].reset_index(drop=True)
    print("Subsample:", d_sample.shape, "pathogenic rate:", d_sample['label'].mean())

    train_df, test_df = train_test_split(
        d_sample, test_size=0.2, stratify=d_sample['label'], random_state=RANDOM_STATE)

    # Gene frequency encoding fit on TRAIN ONLY (avoid leakage); unseen genes in test -> 0
    gene_counts = train_df['GeneSymbol'].value_counts()
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df['GeneFreq'] = train_df['GeneSymbol'].map(gene_counts).fillna(0).apply(np.log1p)
    test_df['GeneFreq'] = test_df['GeneSymbol'].map(gene_counts).fillna(0).apply(np.log1p)

    X_train = train_df[CAT_FEATURES + NUM_FEATURES]
    y_train = train_df['label'].values
    X_test = test_df[CAT_FEATURES + NUM_FEATURES]
    y_test = test_df['label'].values

    preprocess = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_FEATURES),
        ('num', StandardScaler(), NUM_FEATURES),
    ])

    logreg = Pipeline([
        ('prep', preprocess),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)),
    ])
    logreg.fit(X_train, y_train)
    print("Logistic regression trained.")

    rf = Pipeline([
        ('prep', preprocess),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                        class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)),
    ])
    rf.fit(X_train, y_train)
    print("Random forest trained.")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(logreg, os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.joblib"))

    # Persist the exact test split (and train split, for the gene-freq table) for 04_evaluate.py
    train_df.to_csv(os.path.join(SPLIT_DIR, "train_split.csv"), index=False)
    test_df.to_csv(os.path.join(SPLIT_DIR, "test_split.csv"), index=False)
    print("Saved models and train/test splits.")


if __name__ == "__main__":
    main()
