#!/usr/bin/env python3
"""
03_tune_and_ensemble.py — Optuna Hyperparameter Tuning & Weighted Ensembling.

This script executes an advanced Kaggle pipeline to achieve the maximum possible
Cohen's Kappa score on the 26Spring Cell Type Annotation dataset.

Pipeline
--------
  1. Load and preprocess train/test datasets via Binarize → TF-IDF → LSI (49 dims).
  2. Encode cell_type labels to integers.
  3. Optuna Study 1: Tune LightGBM hyperparameters via 5-Fold Stratified CV.
  4. Optuna Study 2: Tune XGBoost hyperparameters via 5-Fold Stratified CV.
  5. Train 3 final models on full train data:
       - Tuned XGBoost
       - Tuned LightGBM
       - Random Forest (Baseline Ensemble Contributor)
  6. Blend predicted probabilities (Soft Voting) on the Test Set:
       - 0.45 * Tuned XGBoost + 0.45 * Tuned LightGBM + 0.10 * Random Forest
  7. Decode predictions and save outputs/submission_ensemble.csv.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config import N_LSI_COMPONENTS, OUTPUT_DIR, RANDOM_STATE, TEST_PATH, TRAIN_PATH
from preprocessing import binarize, preprocess_atacseq, tfidf_normalize

# Filter harmless Optuna/LightGBM warnings to keep logs clean
warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Optuna Objective Functions ─────────────────────────────────────────────────

def objective_lgbm(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold
) -> float:
    """Optuna objective for tuning LightGBM on Cohen's Kappa."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 80, 200),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "verbosity": -1,
        "n_jobs": -1,
    }

    kappas = []
    for train_idx, val_idx in cv.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        model = LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        kappas.append(cohen_kappa_score(y_va, preds))

    return float(np.mean(kappas))


def objective_xgb(
    trial: optuna.Trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold
) -> float:
    """Optuna objective for tuning XGBoost on Cohen's Kappa."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 80, 200),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-8, 10.0, log=True),
        "eval_metric": "mlogloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }

    kappas = []
    for train_idx, val_idx in cv.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        sample_weights = compute_sample_weight("balanced", y_tr)
        model = XGBClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=sample_weights)
        preds = model.predict(X_va)
        kappas.append(cohen_kappa_score(y_va, preds))

    return float(np.mean(kappas))


# ── Main Pipeline ──────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 75)
    logger.info(" scATAC-seq Optuna Tuning & Ensembling Pipeline")
    logger.info("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load & Preprocess Data ──────────────────────────────────────────────
    logger.info("Loading train data from %s …", TRAIN_PATH)
    adata_train = ad.read_h5ad(TRAIN_PATH)
    logger.info("Loading test data from %s …", TEST_PATH)
    adata_test = ad.read_h5ad(TEST_PATH)

    logger.info("\n--- Preprocessing Train Data ---")
    X_train, svd_model = preprocess_atacseq(adata_train, n_components=N_LSI_COMPONENTS)

    logger.info("\n--- Preprocessing Test Data ---")
    X_bin_test = binarize(adata_test.X)
    X_tfidf_test = tfidf_normalize(X_bin_test)
    X_lsi_test_full = svd_model.transform(X_tfidf_test)
    X_test = X_lsi_test_full[:, 1:]
    logger.info("Test embedding shape: %s", X_test.shape)

    # ── 2. Label Encoding ──────────────────────────────────────────────────────
    y_raw = adata_train.obs["cell_type"].values
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_raw)
    logger.info("Classes encoded: %s", label_encoder.classes_)

    # ── 3. Optuna Hyperparameter Tuning ────────────────────────────────────────
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    N_TRIALS = 15  # 15 trials per model keeps execution fast while finding solid improvements

    logger.info("\n--- 🔍 Tuning LightGBM with Optuna (%d Trials) ---", N_TRIALS)
    study_lgb = optuna.create_study(direction="maximize")
    study_lgb.optimize(lambda trial: objective_lgbm(trial, X_train, y_train, skf), n_trials=N_TRIALS)
    logger.info("🌟 Best LightGBM CV Kappa: %.4f", study_lgb.best_value)
    logger.info("   Best Params: %s", study_lgb.best_params)

    logger.info("\n--- 🔍 Tuning XGBoost with Optuna (%d Trials) ---", N_TRIALS)
    study_xgb = optuna.create_study(direction="maximize")
    study_xgb.optimize(lambda trial: objective_xgb(trial, X_train, y_train, skf), n_trials=N_TRIALS)
    logger.info("🌟 Best XGBoost CV Kappa:  %.4f", study_xgb.best_value)
    logger.info("   Best Params: %s", study_xgb.best_params)

    # ── 4. Train Final Models on Full Train Set ────────────────────────────────
    logger.info("\n--- 🏋️ Training Final Models on Full Dataset ---")

    logger.info("Training Tuned LightGBM …")
    best_lgb_params = study_lgb.best_params.copy()
    best_lgb_params.update({"class_weight": "balanced", "random_state": RANDOM_STATE, "verbosity": -1, "n_jobs": -1})
    model_lgb = LGBMClassifier(**best_lgb_params)
    model_lgb.fit(X_train, y_train)

    logger.info("Training Tuned XGBoost …")
    best_xgb_params = study_xgb.best_params.copy()
    best_xgb_params.update({"eval_metric": "mlogloss", "random_state": RANDOM_STATE, "n_jobs": -1})
    model_xgb = XGBClassifier(**best_xgb_params)
    full_sample_weights = compute_sample_weight("balanced", y_train)
    model_xgb.fit(X_train, y_train, sample_weight=full_sample_weights)

    logger.info("Training Random Forest (Ensemble Contributor) …")
    model_rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    model_rf.fit(X_train, y_train)

    # ── 5. Blended Probability Predictions (Soft Voting) ───────────────────────
    logger.info("\n--- 🤝 Blending Predictions on Test Set (Soft Voting) ---")
    logger.info("Weights: 0.45 * Tuned XGBoost + 0.45 * Tuned LightGBM + 0.10 * Random Forest")

    probs_lgb = model_lgb.predict_proba(X_test)
    probs_xgb = model_xgb.predict_proba(X_test)
    probs_rf = model_rf.predict_proba(X_test)

    # Weighted average of predicted probability distributions
    blended_probs = (0.45 * probs_xgb) + (0.45 * probs_lgb) + (0.10 * probs_rf)
    
    # Select class with highest blended probability
    test_preds_encoded = np.argmax(blended_probs, axis=1)
    test_preds_labels = label_encoder.inverse_transform(test_preds_encoded)

    # ── 6. Save Submission ─────────────────────────────────────────────────────
    submission_df = pd.DataFrame({
        "ID": adata_test.obs_names,
        "TARGET": test_preds_labels
    })

    sub_path = OUTPUT_DIR / "submission_ensemble.csv"
    submission_df.to_csv(sub_path, index=False)
    logger.info("\nSuccessfully generated ensemble submission file → %s", sub_path)
    logger.info("First 5 rows of ensemble submission:\n%s", submission_df.head().to_string(index=False))

    logger.info("=" * 75)
    logger.info(" Done! 🏆")
    logger.info("=" * 75)


if __name__ == "__main__":
    main()
