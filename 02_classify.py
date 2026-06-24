#!/usr/bin/env python3
"""
02_classify.py — Baseline Classifier Benchmarking & Submission Generation.

This script establishes a robust classical machine learning benchmark for the
26Spring Cell Type Annotation competition.

Pipeline
--------
  1. Load train.h5ad and test.h5ad
  2. Preprocess train (Binarize → TF-IDF → LSI fit_transform, drop comp 0)
  3. Preprocess test (Binarize → TF-IDF → LSI transform, drop comp 0)
  4. Encode cell_type labels to integers (required by XGBoost/LightGBM)
  5. Benchmark 4 models via 5-Fold Stratified CV on Cohen's Kappa Score:
       - Logistic Regression (Balanced)
       - Random Forest (Balanced)
       - LightGBM (Balanced)
       - XGBoost (with balanced sample weights)
  6. Select the best model, train on full train dataset
  7. Predict test set, inverse_transform labels, save outputs/submission_baseline.csv
"""
from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config import N_LSI_COMPONENTS, OUTPUT_DIR, RANDOM_STATE, TEST_PATH, TRAIN_PATH
from preprocessing import binarize, preprocess_atacseq, tfidf_normalize

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("=" * 70)
    logger.info(" scATAC-seq Classification Benchmark & Submission Pipeline")
    logger.info("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load Data ───────────────────────────────────────────────────────────
    logger.info("Loading train data from %s …", TRAIN_PATH)
    adata_train = ad.read_h5ad(TRAIN_PATH)
    logger.info("Loading test data from %s …", TEST_PATH)
    adata_test = ad.read_h5ad(TEST_PATH)

    logger.info("Train shape: %d cells × %d peaks", adata_train.n_obs, adata_train.n_vars)
    logger.info("Test shape:  %d cells × %d peaks", adata_test.n_obs, adata_test.n_vars)

    # ── 2. Preprocess Train & Test ─────────────────────────────────────────────
    logger.info("\n--- Preprocessing Train Data ---")
    X_train, svd_model = preprocess_atacseq(adata_train, n_components=N_LSI_COMPONENTS)

    logger.info("\n--- Preprocessing Test Data ---")
    logger.info("Step 1/3 – Binarizing test count matrix …")
    X_bin_test = binarize(adata_test.X)
    logger.info("Step 2/3 – TF-IDF normalisation on test …")
    X_tfidf_test = tfidf_normalize(X_bin_test)
    logger.info("Step 3/3 – LSI transform using fitted SVD model …")
    X_lsi_test_full = svd_model.transform(X_tfidf_test)
    X_test = X_lsi_test_full[:, 1:]  # Drop component 0 as in train
    logger.info("Test embedding shape: %s", X_test.shape)

    # ── 3. Label Encoding ──────────────────────────────────────────────────────
    y_raw = adata_train.obs["cell_type"].values
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_raw)
    logger.info("\nClasses found (%d): %s", len(label_encoder.classes_), label_encoder.classes_)

    # ── 4. Define Models for Benchmarking ──────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    # ── 5. Stratified K-Fold CV Benchmarking ───────────────────────────────────
    logger.info("\n--- Running 5-Fold Stratified CV (Metric: Cohen's Kappa) ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_results = {}
    best_model_name = None
    best_mean_kappa = -1.0

    for name, model in models.items():
        kappas = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_cv_train, y_cv_train = X_train[train_idx], y_train[train_idx]
            X_cv_val, y_cv_val = X_train[val_idx], y_train[val_idx]

            fold_model = clone(model)

            # XGBoost requires sample_weight passed to fit() instead of class_weight init param
            if name == "XGBoost":
                sample_weights = compute_sample_weight("balanced", y_cv_train)
                fold_model.fit(X_cv_train, y_cv_train, sample_weight=sample_weights)
            else:
                fold_model.fit(X_cv_train, y_cv_train)

            preds = fold_model.predict(X_cv_val)
            kappa = cohen_kappa_score(y_cv_val, preds)
            kappas.append(kappa)

        mean_kappa = np.mean(kappas)
        std_kappa = np.std(kappas)
        cv_results[name] = (mean_kappa, std_kappa)

        logger.info(
            "▸ %-20s │ CV Cohen's Kappa: %.4f ± %.4f", name, mean_kappa, std_kappa
        )

        if mean_kappa > best_mean_kappa:
            best_mean_kappa = mean_kappa
            best_model_name = name

    logger.info("\n🌟 Best Model: %s (Mean Kappa: %.4f)", best_model_name, best_mean_kappa)

    # ── 6. Full Training & Submission Generation ───────────────────────────────
    logger.info("\n--- Training Best Model (%s) on Full Train Set ---", best_model_name)
    final_model = clone(models[best_model_name])

    if best_model_name == "XGBoost":
        full_sample_weights = compute_sample_weight("balanced", y_train)
        final_model.fit(X_train, y_train, sample_weight=full_sample_weights)
    else:
        final_model.fit(X_train, y_train)

    logger.info("Predicting on test set (%d cells) …", X_test.shape[0])
    test_preds_encoded = final_model.predict(X_test)
    test_preds_labels = label_encoder.inverse_transform(test_preds_encoded)

    # Submission format: ID,TARGET (where ID is obs_names)
    submission_df = pd.DataFrame({
        "ID": adata_test.obs_names,
        "TARGET": test_preds_labels
    })

    sub_path = OUTPUT_DIR / "submission_baseline.csv"
    submission_df.to_csv(sub_path, index=False)
    logger.info("Successfully generated submission file → %s", sub_path)
    logger.info("First 5 rows of submission:\n%s", submission_df.head().to_string(index=False))

    logger.info("=" * 70)
    logger.info(" Done! ✅")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
