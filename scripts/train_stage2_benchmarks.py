"""Train Stage 2 benchmark models (RF, LightGBM, Logistic Regression).

Runs two phases:
  Phase 1: Tune hyperparameters on a season-subset of training data;
           generate SHAP and permutation importance analysis.
  Phase 2: Tune on full train split with validation split, then retrain on
           combined train+val and evaluate on train+val (in-sample) and test
           (out-of-sample). Generate calibration plots, accuracy-by-probability,
           and enriched Brier scores (with accuracy and log loss).

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_benchmarks.py

Outputs:
    src/stage_2_models/analytics/  — all diagnostic files
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

import numpy as np  # noqa: E402

from src.stage_2_models.benchmark_models import (  # noqa: E402
    AnalyticsGenerator,
    DataSplitter,
    LightGBMBenchmark,
    LogisticRegressionBenchmark,
    PrecomputedModel,
    RandomForestBenchmark,
    _LOGREG_FULL_PARAM_GRID,
    _LOGREG_RF_PARAM_GRID,
    _REDUCED_LR_FEATURE_COLS,
    _REDUCED_LR_PARAM_GRID,
    _REDUCED_RF_FEATURE_COLS,
    _REDUCED_RF_PARAM_GRID,
    _RF_FEATURE_COLS,
    _SIMPLEST_LR_FEATURE_COLS,
    _SIMPLEST_LR_PARAM_GRID,
    _SIMPLEST_RF_FEATURE_COLS,
    _SIMPLEST_RF_PARAM_GRID,
)


def main() -> None:
    start = time.time()

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    data_path = Path("data/stage2_dataset.parquet")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("Dataset shape: %d rows x %d columns", *df.shape)

    # ------------------------------------------------------------------
    # 2. Split data
    # ------------------------------------------------------------------
    splitter = DataSplitter()
    train, val, test = splitter.split(df)

    analytics_dir = Path("src/stage_2_models/analytics")
    generator = AnalyticsGenerator(output_dir=analytics_dir)

    # Clear brier_scores.txt for a fresh run
    brier_path = analytics_dir / "brier_scores.txt"
    if brier_path.exists():
        brier_path.unlink()

    # ==================================================================
    # PHASE 1: Hyperparameter tuning + feature importance on subset
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning on season subset")
    logger.info("=" * 60)

    p1_train, p1_val = splitter.phase1_subset(train)
    y_p1_train = p1_train["target_a_wins"].to_numpy()
    y_p1_val = p1_val["target_a_wins"].to_numpy()

    # --- Random Forest Phase 1 ---
    logger.info("-" * 40)
    logger.info("Random Forest — Phase 1")
    logger.info("-" * 40)

    rf = RandomForestBenchmark(random_state=42)
    rf_feature_cols = rf.get_feature_cols(p1_train)
    X_p1_train_rf = rf.prepare_X(p1_train)
    X_p1_val_rf = rf.prepare_X(p1_val)

    rf_best_params = rf.tune(X_p1_train_rf, y_p1_train, X_p1_val_rf, y_p1_val)
    rf.fit(X_p1_train_rf, y_p1_train, params=rf_best_params)

    logger.info(
        "RF Phase 1 — Train Brier: %.4f | OOS Brier: %.4f",
        rf.brier_score(X_p1_train_rf, y_p1_train),
        rf.brier_score(X_p1_val_rf, y_p1_val),
    )

    generator.run_feature_importance(
        rf, "rf", X_p1_train_rf, y_p1_train,
        X_p1_val_rf, y_p1_val, rf_feature_cols,
    )

    # --- LightGBM Phase 1 ---
    logger.info("-" * 40)
    logger.info("LightGBM — Phase 1")
    logger.info("-" * 40)

    lgbm = LightGBMBenchmark(random_state=42)
    lgbm_feature_cols = lgbm.get_feature_cols(p1_train)
    X_p1_train_lgbm = lgbm.prepare_X(p1_train)
    X_p1_val_lgbm = lgbm.prepare_X(p1_val)

    lgbm_best_params = lgbm.tune(
        X_p1_train_lgbm, y_p1_train, X_p1_val_lgbm, y_p1_val
    )
    lgbm.fit(
        X_p1_train_lgbm, y_p1_train,
        X_val=X_p1_val_lgbm, y_val=y_p1_val,
        params=lgbm_best_params,
    )

    logger.info(
        "LGBM Phase 1 — Train Brier: %.4f | OOS Brier: %.4f",
        lgbm.brier_score(X_p1_train_lgbm, y_p1_train),
        lgbm.brier_score(X_p1_val_lgbm, y_p1_val),
    )

    generator.run_feature_importance(
        lgbm, "lgbm", X_p1_train_lgbm, y_p1_train,
        X_p1_val_lgbm, y_p1_val, lgbm_feature_cols,
    )

    # --- Logistic Regression (RF features) Phase 1 ---
    logger.info("-" * 40)
    logger.info("Logistic Regression (RF features) — Phase 1")
    logger.info("-" * 40)

    logreg_rf = LogisticRegressionBenchmark(
        feature_cols=_RF_FEATURE_COLS,
        nan_strategy="fill_map",
        param_grid=_LOGREG_RF_PARAM_GRID,
        random_state=42,
    )
    logreg_rf_feature_cols = logreg_rf.get_feature_cols(p1_train)
    X_p1_train_lr_rf = logreg_rf.prepare_X(p1_train)
    X_p1_val_lr_rf = logreg_rf.prepare_X(p1_val)

    logreg_rf_best_params = logreg_rf.tune(
        X_p1_train_lr_rf, y_p1_train, X_p1_val_lr_rf, y_p1_val
    )
    logreg_rf.fit(X_p1_train_lr_rf, y_p1_train, params=logreg_rf_best_params)

    logger.info(
        "LogReg-RF Phase 1 — Train Brier: %.4f | OOS Brier: %.4f",
        logreg_rf.brier_score(X_p1_train_lr_rf, y_p1_train),
        logreg_rf.brier_score(X_p1_val_lr_rf, y_p1_val),
    )

    generator.run_feature_importance(
        logreg_rf, "logreg_rf", X_p1_train_lr_rf, y_p1_train,
        X_p1_val_lr_rf, y_p1_val, logreg_rf_feature_cols,
    )

    # --- Logistic Regression (full features) Phase 1 ---
    logger.info("-" * 40)
    logger.info("Logistic Regression (full features) — Phase 1")
    logger.info("-" * 40)

    logreg_full = LogisticRegressionBenchmark(
        feature_cols="all",
        nan_strategy="median",
        param_grid=_LOGREG_FULL_PARAM_GRID,
        random_state=42,
    )
    logreg_full_feature_cols = logreg_full.get_feature_cols(p1_train)
    logreg_full.fit_imputer(p1_train)
    X_p1_train_lr_full = logreg_full.prepare_X(p1_train)
    X_p1_val_lr_full = logreg_full.prepare_X(p1_val)

    logreg_full_best_params = logreg_full.tune(
        X_p1_train_lr_full, y_p1_train, X_p1_val_lr_full, y_p1_val
    )
    logreg_full.fit(
        X_p1_train_lr_full, y_p1_train, params=logreg_full_best_params
    )

    logger.info(
        "LogReg-Full Phase 1 — Train Brier: %.4f | OOS Brier: %.4f",
        logreg_full.brier_score(X_p1_train_lr_full, y_p1_train),
        logreg_full.brier_score(X_p1_val_lr_full, y_p1_val),
    )

    generator.run_feature_importance(
        logreg_full, "logreg_full", X_p1_train_lr_full, y_p1_train,
        X_p1_val_lr_full, y_p1_val, logreg_full_feature_cols,
    )

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs)", phase1_elapsed)

    # ==================================================================
    # PHASE 2: Tune on train→val, retrain on train+val, evaluate on test
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Tune on train→val, retrain on train+val, eval on test")
    logger.info("=" * 60)

    y_train = train["target_a_wins"].to_numpy()
    y_val = val["target_a_wins"].to_numpy()
    y_test = test["target_a_wins"].to_numpy()
    trainval = pd.concat([train, val], ignore_index=True)
    y_trainval = trainval["target_a_wins"].to_numpy()

    # --- Random Forest Phase 2 ---
    logger.info("-" * 40)
    logger.info("Random Forest — Phase 2")
    logger.info("-" * 40)

    rf_full = RandomForestBenchmark(random_state=42)
    rf_full.get_feature_cols(train)
    X_train_rf = rf_full.prepare_X(train)
    X_val_rf = rf_full.prepare_X(val)

    rf_full_params = rf_full.tune(X_train_rf, y_train, X_val_rf, y_val)

    # Retrain on train+val, evaluate on test
    X_trainval_rf = rf_full.prepare_X(trainval)
    X_test_rf = rf_full.prepare_X(test)
    rf_full.fit(X_trainval_rf, y_trainval, params=rf_full_params)

    logger.info(
        "RF Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        rf_full.brier_score(X_trainval_rf, y_trainval),
        rf_full.brier_score(X_test_rf, y_test),
    )

    generator.run_diagnostics(
        rf_full, "rf", X_trainval_rf, y_trainval, X_test_rf, y_test,
        n_regressors=len(rf_full._feature_cols),
    )

    # --- LightGBM Phase 2 ---
    logger.info("-" * 40)
    logger.info("LightGBM — Phase 2")
    logger.info("-" * 40)

    lgbm_full = LightGBMBenchmark(random_state=42)
    lgbm_full.get_feature_cols(train)
    X_train_lgbm = lgbm_full.prepare_X(train)
    X_val_lgbm = lgbm_full.prepare_X(val)

    lgbm_full_params = lgbm_full.tune(
        X_train_lgbm, y_train, X_val_lgbm, y_val
    )

    # Retrain on train+val with fixed n_estimators (no early stopping)
    X_trainval_lgbm = lgbm_full.prepare_X(trainval)
    X_test_lgbm = lgbm_full.prepare_X(test)
    lgbm_full.fit(X_trainval_lgbm, y_trainval, params=lgbm_full_params)

    logger.info(
        "LGBM Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        lgbm_full.brier_score(X_trainval_lgbm, y_trainval),
        lgbm_full.brier_score(X_test_lgbm, y_test),
    )

    generator.run_diagnostics(
        lgbm_full, "lgbm", X_trainval_lgbm, y_trainval, X_test_lgbm, y_test,
        n_regressors=len(lgbm_full._feature_cols),
    )

    # --- Logistic Regression (RF features) Phase 2 ---
    logger.info("-" * 40)
    logger.info("Logistic Regression (RF features) — Phase 2")
    logger.info("-" * 40)

    logreg_rf_p2 = LogisticRegressionBenchmark(
        feature_cols=_RF_FEATURE_COLS,
        nan_strategy="fill_map",
        param_grid=_LOGREG_RF_PARAM_GRID,
        random_state=42,
    )
    logreg_rf_p2.get_feature_cols(train)
    X_train_lr_rf = logreg_rf_p2.prepare_X(train)
    X_val_lr_rf = logreg_rf_p2.prepare_X(val)

    logreg_rf_p2_params = logreg_rf_p2.tune(
        X_train_lr_rf, y_train, X_val_lr_rf, y_val
    )

    # Retrain on train+val
    X_trainval_lr_rf = logreg_rf_p2.prepare_X(trainval)
    X_test_lr_rf = logreg_rf_p2.prepare_X(test)
    logreg_rf_p2.fit(X_trainval_lr_rf, y_trainval, params=logreg_rf_p2_params)

    logger.info(
        "LogReg-RF Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        logreg_rf_p2.brier_score(X_trainval_lr_rf, y_trainval),
        logreg_rf_p2.brier_score(X_test_lr_rf, y_test),
    )

    generator.run_diagnostics(
        logreg_rf_p2, "logreg_rf", X_trainval_lr_rf, y_trainval,
        X_test_lr_rf, y_test,
        n_regressors=len(logreg_rf_p2._feature_cols),
    )

    # --- Logistic Regression (full features) Phase 2 ---
    logger.info("-" * 40)
    logger.info("Logistic Regression (full features) — Phase 2")
    logger.info("-" * 40)

    logreg_full_p2 = LogisticRegressionBenchmark(
        feature_cols="all",
        nan_strategy="median",
        param_grid=_LOGREG_FULL_PARAM_GRID,
        random_state=42,
    )
    logreg_full_p2.get_feature_cols(train)
    logreg_full_p2.fit_imputer(train)
    X_train_lr_full = logreg_full_p2.prepare_X(train)
    X_val_lr_full = logreg_full_p2.prepare_X(val)

    logreg_full_p2_params = logreg_full_p2.tune(
        X_train_lr_full, y_train, X_val_lr_full, y_val
    )

    # Retrain on train+val (re-fit imputer on combined data)
    logreg_full_p2.fit_imputer(trainval)
    X_trainval_lr_full = logreg_full_p2.prepare_X(trainval)
    X_test_lr_full = logreg_full_p2.prepare_X(test)
    logreg_full_p2.fit(X_trainval_lr_full, y_trainval, params=logreg_full_p2_params)

    logger.info(
        "LogReg-Full Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        logreg_full_p2.brier_score(X_trainval_lr_full, y_trainval),
        logreg_full_p2.brier_score(X_test_lr_full, y_test),
    )

    generator.run_diagnostics(
        logreg_full_p2, "logreg_full", X_trainval_lr_full, y_trainval,
        X_test_lr_full, y_test,
        n_regressors=len(logreg_full_p2._feature_cols),
    )

    # --- Ensemble (simple average of 4 models) ---
    logger.info("-" * 40)
    logger.info("Ensemble (average of 4 models) — Phase 2")
    logger.info("-" * 40)

    ens_n_regressors = max(
        len(rf_full._feature_cols),
        len(lgbm_full._feature_cols),
        len(logreg_rf_p2._feature_cols),
        len(logreg_full_p2._feature_cols),
    )

    ens_trainval_probs = np.mean([
        rf_full.predict_proba(X_trainval_rf),
        lgbm_full.predict_proba(X_trainval_lgbm),
        logreg_rf_p2.predict_proba(X_trainval_lr_rf),
        logreg_full_p2.predict_proba(X_trainval_lr_full),
    ], axis=0)
    ens_test_probs = np.mean([
        rf_full.predict_proba(X_test_rf),
        lgbm_full.predict_proba(X_test_lgbm),
        logreg_rf_p2.predict_proba(X_test_lr_rf),
        logreg_full_p2.predict_proba(X_test_lr_full),
    ], axis=0)

    ens_trainval_model = PrecomputedModel(ens_trainval_probs)
    ens_test_model = PrecomputedModel(ens_test_probs)

    logger.info(
        "Ensemble Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        ens_trainval_model.brier_score(None, y_trainval),
        ens_test_model.brier_score(None, y_test),
    )

    generator._save_calibration_plot(
        ens_trainval_model, "ensemble", None, y_trainval, "in_sample"
    )
    generator._save_calibration_plot(
        ens_test_model, "ensemble", None, y_test, "test"
    )
    generator._save_accuracy_by_prob_plot(
        ens_trainval_model, "ensemble", None, y_trainval, "in_sample"
    )
    generator._save_accuracy_by_prob_plot(
        ens_test_model, "ensemble", None, y_test, "test"
    )

    # Write ensemble Brier scores with enriched format
    brier_path = analytics_dir / "brier_scores.txt"
    with brier_path.open("a") as f:
        in_brier = ens_trainval_model.brier_score(None, y_trainval)
        in_acc = ens_trainval_model.accuracy_rate(None, y_trainval)
        in_ll = ens_trainval_model.log_loss(None, y_trainval)
        f.write(
            f"{'ensemble':<25}{'in_sample':<12}{ens_n_regressors:>8}"
            f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
        )
        test_brier = ens_test_model.brier_score(None, y_test)
        test_acc = ens_test_model.accuracy_rate(None, y_test)
        test_ll = ens_test_model.log_loss(None, y_test)
        f.write(
            f"{'ensemble':<25}{'test':<12}{ens_n_regressors:>8}"
            f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
        )

    # ==================================================================
    # PHASE 2 (continued): Reduced-feature benchmark models
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2 (continued): Reduced-feature benchmarks")
    logger.info("=" * 60)

    # --- Random Forest Reduced ---
    logger.info("-" * 40)
    logger.info("Random Forest Reduced — Phase 2")
    logger.info("-" * 40)

    rf_reduced = RandomForestBenchmark(
        feature_cols=_REDUCED_RF_FEATURE_COLS,
        nan_fill={},
        param_grid=_REDUCED_RF_PARAM_GRID,
        random_state=42,
    )
    rf_reduced.get_feature_cols(train)
    X_train_rf_red = rf_reduced.prepare_X(train)
    X_val_rf_red = rf_reduced.prepare_X(val)

    rf_red_params = rf_reduced.tune(X_train_rf_red, y_train, X_val_rf_red, y_val)

    X_trainval_rf_red = rf_reduced.prepare_X(trainval)
    X_test_rf_red = rf_reduced.prepare_X(test)
    rf_reduced.fit(X_trainval_rf_red, y_trainval, params=rf_red_params)

    logger.info(
        "RF Reduced — In-sample Brier: %.4f | Test Brier: %.4f",
        rf_reduced.brier_score(X_trainval_rf_red, y_trainval),
        rf_reduced.brier_score(X_test_rf_red, y_test),
    )

    generator.run_diagnostics(
        rf_reduced, "rf_reduced", X_trainval_rf_red, y_trainval,
        X_test_rf_red, y_test,
        n_regressors=len(rf_reduced._feature_cols),
    )

    # --- Logistic Regression Reduced ---
    logger.info("-" * 40)
    logger.info("Logistic Regression Reduced — Phase 2")
    logger.info("-" * 40)

    logreg_reduced = LogisticRegressionBenchmark(
        feature_cols=_REDUCED_LR_FEATURE_COLS,
        nan_strategy="fill_map",
        param_grid=_REDUCED_LR_PARAM_GRID,
        random_state=42,
    )
    logreg_reduced.get_feature_cols(train)
    X_train_lr_red = logreg_reduced.prepare_X(train)
    X_val_lr_red = logreg_reduced.prepare_X(val)

    logreg_red_params = logreg_reduced.tune(
        X_train_lr_red, y_train, X_val_lr_red, y_val
    )

    X_trainval_lr_red = logreg_reduced.prepare_X(trainval)
    X_test_lr_red = logreg_reduced.prepare_X(test)
    logreg_reduced.fit(X_trainval_lr_red, y_trainval, params=logreg_red_params)

    logger.info(
        "LogReg Reduced — In-sample Brier: %.4f | Test Brier: %.4f",
        logreg_reduced.brier_score(X_trainval_lr_red, y_trainval),
        logreg_reduced.brier_score(X_test_lr_red, y_test),
    )

    generator.run_diagnostics(
        logreg_reduced, "logreg_reduced",
        X_trainval_lr_red, y_trainval, X_test_lr_red, y_test,
        n_regressors=len(logreg_reduced._feature_cols),
    )

    # --- Ensemble Reduced ---
    logger.info("-" * 40)
    logger.info("Ensemble Reduced (average of 2 reduced models) — Phase 2")
    logger.info("-" * 40)

    ens_red_n_regressors = max(
        len(rf_reduced._feature_cols),
        len(logreg_reduced._feature_cols),
    )

    ens_red_trainval_probs = np.mean([
        rf_reduced.predict_proba(X_trainval_rf_red),
        logreg_reduced.predict_proba(X_trainval_lr_red),
    ], axis=0)
    ens_red_test_probs = np.mean([
        rf_reduced.predict_proba(X_test_rf_red),
        logreg_reduced.predict_proba(X_test_lr_red),
    ], axis=0)

    ens_red_trainval_model = PrecomputedModel(ens_red_trainval_probs)
    ens_red_test_model = PrecomputedModel(ens_red_test_probs)

    logger.info(
        "Ensemble Reduced — In-sample Brier: %.4f | Test Brier: %.4f",
        ens_red_trainval_model.brier_score(None, y_trainval),
        ens_red_test_model.brier_score(None, y_test),
    )

    generator._save_calibration_plot(
        ens_red_trainval_model, "ensemble_reduced", None, y_trainval, "in_sample"
    )
    generator._save_calibration_plot(
        ens_red_test_model, "ensemble_reduced", None, y_test, "test"
    )
    generator._save_accuracy_by_prob_plot(
        ens_red_trainval_model, "ensemble_reduced", None, y_trainval, "in_sample"
    )
    generator._save_accuracy_by_prob_plot(
        ens_red_test_model, "ensemble_reduced", None, y_test, "test"
    )

    with brier_path.open("a") as f:
        in_brier = ens_red_trainval_model.brier_score(None, y_trainval)
        in_acc = ens_red_trainval_model.accuracy_rate(None, y_trainval)
        in_ll = ens_red_trainval_model.log_loss(None, y_trainval)
        f.write(
            f"{'ensemble_reduced':<25}{'in_sample':<12}{ens_red_n_regressors:>8}"
            f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
        )
        test_brier = ens_red_test_model.brier_score(None, y_test)
        test_acc = ens_red_test_model.accuracy_rate(None, y_test)
        test_ll = ens_red_test_model.log_loss(None, y_test)
        f.write(
            f"{'ensemble_reduced':<25}{'test':<12}{ens_red_n_regressors:>8}"
            f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
        )

    # ==================================================================
    # PHASE 2 (continued): Simplest-feature benchmark models
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2 (continued): Simplest-feature benchmarks")
    logger.info("=" * 60)

    # --- Random Forest Simplest ---
    logger.info("-" * 40)
    logger.info("Random Forest Simplest — Phase 2")
    logger.info("-" * 40)

    rf_simplest = RandomForestBenchmark(
        feature_cols=_SIMPLEST_RF_FEATURE_COLS,
        nan_fill={},
        param_grid=_SIMPLEST_RF_PARAM_GRID,
        random_state=42,
    )
    rf_simplest.get_feature_cols(train)
    X_train_rf_sim = rf_simplest.prepare_X(train)
    X_val_rf_sim = rf_simplest.prepare_X(val)

    rf_sim_params = rf_simplest.tune(X_train_rf_sim, y_train, X_val_rf_sim, y_val)

    X_trainval_rf_sim = rf_simplest.prepare_X(trainval)
    X_test_rf_sim = rf_simplest.prepare_X(test)
    rf_simplest.fit(X_trainval_rf_sim, y_trainval, params=rf_sim_params)

    logger.info(
        "RF Simplest — In-sample Brier: %.4f | Test Brier: %.4f",
        rf_simplest.brier_score(X_trainval_rf_sim, y_trainval),
        rf_simplest.brier_score(X_test_rf_sim, y_test),
    )

    generator.run_diagnostics(
        rf_simplest, "rf_simplest", X_trainval_rf_sim, y_trainval,
        X_test_rf_sim, y_test,
        n_regressors=len(rf_simplest._feature_cols),
    )

    # --- Logistic Regression Simplest ---
    logger.info("-" * 40)
    logger.info("Logistic Regression Simplest — Phase 2")
    logger.info("-" * 40)

    logreg_simplest = LogisticRegressionBenchmark(
        feature_cols=_SIMPLEST_LR_FEATURE_COLS,
        nan_strategy="fill_map",
        param_grid=_SIMPLEST_LR_PARAM_GRID,
        random_state=42,
    )
    logreg_simplest.get_feature_cols(train)
    X_train_lr_sim = logreg_simplest.prepare_X(train)
    X_val_lr_sim = logreg_simplest.prepare_X(val)

    logreg_sim_params = logreg_simplest.tune(
        X_train_lr_sim, y_train, X_val_lr_sim, y_val
    )

    X_trainval_lr_sim = logreg_simplest.prepare_X(trainval)
    X_test_lr_sim = logreg_simplest.prepare_X(test)
    logreg_simplest.fit(X_trainval_lr_sim, y_trainval, params=logreg_sim_params)

    logger.info(
        "LogReg Simplest — In-sample Brier: %.4f | Test Brier: %.4f",
        logreg_simplest.brier_score(X_trainval_lr_sim, y_trainval),
        logreg_simplest.brier_score(X_test_lr_sim, y_test),
    )

    generator.run_diagnostics(
        logreg_simplest, "logreg_simplest",
        X_trainval_lr_sim, y_trainval, X_test_lr_sim, y_test,
        n_regressors=len(logreg_simplest._feature_cols),
    )

    # --- Ensemble Simplest ---
    logger.info("-" * 40)
    logger.info("Ensemble Simplest (average of 2 simplest models) — Phase 2")
    logger.info("-" * 40)

    ens_sim_n_regressors = max(
        len(rf_simplest._feature_cols),
        len(logreg_simplest._feature_cols),
    )

    ens_sim_trainval_probs = np.mean([
        rf_simplest.predict_proba(X_trainval_rf_sim),
        logreg_simplest.predict_proba(X_trainval_lr_sim),
    ], axis=0)
    ens_sim_test_probs = np.mean([
        rf_simplest.predict_proba(X_test_rf_sim),
        logreg_simplest.predict_proba(X_test_lr_sim),
    ], axis=0)

    ens_sim_trainval_model = PrecomputedModel(ens_sim_trainval_probs)
    ens_sim_test_model = PrecomputedModel(ens_sim_test_probs)

    logger.info(
        "Ensemble Simplest — In-sample Brier: %.4f | Test Brier: %.4f",
        ens_sim_trainval_model.brier_score(None, y_trainval),
        ens_sim_test_model.brier_score(None, y_test),
    )

    generator._save_calibration_plot(
        ens_sim_trainval_model, "ensemble_simplest", None, y_trainval, "in_sample"
    )
    generator._save_calibration_plot(
        ens_sim_test_model, "ensemble_simplest", None, y_test, "test"
    )
    generator._save_accuracy_by_prob_plot(
        ens_sim_trainval_model, "ensemble_simplest", None, y_trainval, "in_sample"
    )
    generator._save_accuracy_by_prob_plot(
        ens_sim_test_model, "ensemble_simplest", None, y_test, "test"
    )

    with brier_path.open("a") as f:
        in_brier = ens_sim_trainval_model.brier_score(None, y_trainval)
        in_acc = ens_sim_trainval_model.accuracy_rate(None, y_trainval)
        in_ll = ens_sim_trainval_model.log_loss(None, y_trainval)
        f.write(
            f"{'ensemble_simplest':<25}{'in_sample':<12}{ens_sim_n_regressors:>8}"
            f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
        )
        test_brier = ens_sim_test_model.brier_score(None, y_test)
        test_acc = ens_sim_test_model.accuracy_rate(None, y_test)
        test_ll = ens_sim_test_model.log_loss(None, y_test)
        f.write(
            f"{'ensemble_simplest':<25}{'test':<12}{ens_sim_n_regressors:>8}"
            f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("All analytics saved to %s", analytics_dir)
    logger.info("Total runtime: %.1f seconds (%.1f minutes)", total_elapsed, total_elapsed / 60)
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Benchmark training failed!")
        sys.exit(1)
