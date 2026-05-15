"""Train Stage 2 XGBoost model with A/B swap augmentation.

Runs two phases:
  Phase 1: Tune hyperparameters on augmented train → non-augmented val;
           generate SHAP and permutation importance analysis.
           Tuning runs in parallel using spawn-mode multiprocessing.
  Phase 2: Retrain best config on augmented train+val with fixed n_estimators
           (no early stopping), evaluate on non-augmented train+val (in-sample)
           and non-augmented test (out-of-sample). Generate calibration plots,
           accuracy-by-probability, and enriched Brier scores.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_xgboost.py [--n-workers 4] [--n-configs 120]

Outputs:
    src/stage_2_models/analytics/  — all diagnostic files
"""

from __future__ import annotations

import argparse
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

from src.stage_2_models.benchmark_models import (  # noqa: E402
    AnalyticsGenerator,
    DataSplitter,
    XGBoostBenchmark,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------


def _augment_with_swap(df: pd.DataFrame) -> pd.DataFrame:
    """Augment a DataFrame by appending A/B-swapped copies of all rows.

    Uses ``_build_swapped_df`` which handles all feature column swap/negate
    logic and flips ``target_a_wins``.

    Parameters
    ----------
    df : DataFrame
        Must contain ``target_a_wins`` and feature columns.

    Returns
    -------
    DataFrame
        Concatenation of original + swapped rows (2x the input size).
    """
    swapped = _build_swapped_df(df)
    return pd.concat([df, swapped], ignore_index=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 XGBoost model with A/B swap augmentation."
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="Number of parallel worker processes for tuning (default: 4). "
        "Set to 1 for sequential tuning.",
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=120,
        help="Number of random hyperparameter configurations to evaluate "
        "(default: 120).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    start = time.time()

    logger.info(
        "Settings: n_workers=%d, n_configs=%d", args.n_workers, args.n_configs
    )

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

    # Clear previous xgboost entries from brier_scores.txt
    brier_path = analytics_dir / "brier_scores.txt"
    if brier_path.exists():
        lines = brier_path.read_text().splitlines(keepends=True)
        lines = [ln for ln in lines if not ln.startswith("xgboost")]
        brier_path.write_text("".join(lines))

    y_train = train["target_a_wins"].to_numpy()
    y_val = val["target_a_wins"].to_numpy()
    y_test = test["target_a_wins"].to_numpy()

    # ------------------------------------------------------------------
    # 3. Augment training data
    # ------------------------------------------------------------------
    train_aug = _augment_with_swap(train)
    y_train_aug = train_aug["target_a_wins"].to_numpy()
    logger.info(
        "Augmented train: %d rows (original %d)", len(train_aug), len(train)
    )

    # ==================================================================
    # PHASE 1: Tune on augmented train → non-augmented val
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning (augmented train → val)")
    logger.info("=" * 60)

    xgb_model = XGBoostBenchmark(
        random_state=42,
        n_search_iter=args.n_configs,
        n_tune_workers=args.n_workers,
    )
    feature_cols = xgb_model.get_feature_cols(train)

    X_train_aug = xgb_model.prepare_X(train_aug)
    X_val = xgb_model.prepare_X(val)
    X_train = xgb_model.prepare_X(train)

    best_params = xgb_model.tune(X_train_aug, y_train_aug, X_val, y_val)

    # Refit on augmented train with best params for feature importance
    xgb_model.fit(X_train_aug, y_train_aug, params=best_params)

    logger.info(
        "XGB Phase 1 — Train Brier: %.4f | Val Brier: %.4f",
        xgb_model.brier_score(X_train, y_train),
        xgb_model.brier_score(X_val, y_val),
    )

    # Feature importance on non-augmented val
    generator.run_feature_importance(
        xgb_model,
        "xgboost",
        X_train,
        y_train,
        X_val,
        y_val,
        feature_cols,
    )

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs)", phase1_elapsed)

    # ==================================================================
    # PHASE 2: Retrain on augmented train+val, evaluate on test
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "PHASE 2: Retrain on augmented train+val, eval on test"
    )
    logger.info("=" * 60)

    trainval = pd.concat([train, val], ignore_index=True)
    y_trainval = trainval["target_a_wins"].to_numpy()

    trainval_aug = _augment_with_swap(trainval)
    y_trainval_aug = trainval_aug["target_a_wins"].to_numpy()
    logger.info(
        "Augmented train+val: %d rows (original %d)",
        len(trainval_aug),
        len(trainval),
    )

    xgb_final = XGBoostBenchmark(random_state=42)
    xgb_final.get_feature_cols(trainval)

    X_trainval_aug = xgb_final.prepare_X(trainval_aug)
    X_trainval = xgb_final.prepare_X(trainval)
    X_test = xgb_final.prepare_X(test)

    # Fixed n_estimators from Phase 1, NO early stopping
    xgb_final.fit(X_trainval_aug, y_trainval_aug, params=best_params)

    logger.info(
        "XGB Phase 2 — In-sample Brier: %.4f | Test Brier: %.4f",
        xgb_final.brier_score(X_trainval, y_trainval),
        xgb_final.brier_score(X_test, y_test),
    )

    # Diagnostics: calibration, accuracy-by-prob, brier scores
    generator.run_diagnostics(
        xgb_final,
        "xgboost",
        X_trainval,
        y_trainval,
        X_test,
        y_test,
        n_regressors=len(xgb_final._feature_cols),
    )

    # SHAP + permutation importance on test data
    logger.info("Running SHAP and permutation importance on test data...")
    generator._save_shap(xgb_final, "xgboost_test", X_test, feature_cols)
    generator._save_permutation_importance(
        xgb_final, "xgboost_test", X_test, y_test, feature_cols
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("All analytics saved to %s", analytics_dir)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed,
        total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("XGBoost training failed!")
        sys.exit(1)
