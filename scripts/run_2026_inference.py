"""2026 Kaggle March Madness inference script.

Trains an ensemble of 4 models (residual_boosted, xgboost, lgbm_increased,
logreg_increased) on historical tournament data, predicts on 2026 matchups
using augmented averaging, and writes a submission CSV.

All models use the _INCREASED_FEATURE_SET_COLS feature set.  Training uses
a 70/30 season-level train/val split (excluding 2020), with hyperparameter
tuning on the train→val split.  Final models are retrained on the combined
train+val data before inference.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_2026_inference.py [--n-workers 4] [--n-xgb-configs 250]

Outputs:
    kaggle_march_madness_2026_submissions.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

from src.stage_2_models.benchmark_models import (  # noqa: E402
    LightGBMBenchmark,
    LogisticRegressionBenchmark,
    ResidualBoostedModel,
    XGBoostBenchmark,
    _INCREASED_FEATURE_SET_COLS,
    _LOGREG_FULL_PARAM_GRID,
    _METADATA_COLS,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_CSV = Path("kaggle_march_madness_2026_submissions.csv")


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------


def _split_train_val(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split historical data into 70% train / 30% val by season.

    Excludes season 2020 (no tournament games).

    Parameters
    ----------
    df : DataFrame
        Full Stage 2 dataset (all historical seasons).
    random_state : int
        Seed for shuffling seasons.

    Returns
    -------
    train, val : DataFrames
    """
    remaining = df[df["Season"] != 2020].copy()

    seasons = np.array(sorted(remaining["Season"].unique()))
    rng = np.random.default_rng(random_state)
    rng.shuffle(seasons)

    n_train = int(len(seasons) * 0.70)
    train_seasons = set(seasons[:n_train].tolist())
    val_seasons = set(seasons[n_train:].tolist())

    train = remaining[remaining["Season"].isin(train_seasons)].copy().reset_index(drop=True)
    val = remaining[remaining["Season"].isin(val_seasons)].copy().reset_index(drop=True)

    logger.info(
        "Data split — Train: %d rows (%d seasons: %s) | Val: %d rows (%d seasons: %s)",
        len(train), len(train_seasons), sorted(train_seasons),
        len(val), len(val_seasons), sorted(val_seasons),
    )
    return train, val


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


def _augment_with_swap(df: pd.DataFrame) -> pd.DataFrame:
    """Augment by appending A/B-swapped copies (2x rows)."""
    swapped = _build_swapped_df(df)
    return pd.concat([df, swapped], ignore_index=True)


# ---------------------------------------------------------------------------
# Augmented-average inference
# ---------------------------------------------------------------------------


def _augmented_avg_predictions(
    model: object,
    inference_df: pd.DataFrame,
    prepare_fn: callable,
) -> np.ndarray:
    """Predict on canonical + swapped orderings and average for denoising.

    Parameters
    ----------
    model : object
        Must have a ``predict_proba(X) -> 1D array`` method.
    inference_df : DataFrame
        Non-augmented inference data.
    prepare_fn : callable
        Function that takes a DataFrame and returns the feature matrix.

    Returns
    -------
    averaged : ndarray
        Denoised predictions for the N original matchups.
    """
    aug_df = _augment_with_swap(inference_df)
    N = len(inference_df)
    X_aug = prepare_fn(aug_df)
    preds_all = model.predict_proba(X_aug)
    canonical_preds = preds_all[:N]
    swapped_preds = 1.0 - preds_all[N:]
    return 0.5 * canonical_preds + 0.5 * swapped_preds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_metrics(
    preds: np.ndarray, y_true: np.ndarray,
) -> dict[str, float]:
    """Compute Brier score, log loss, and accuracy."""
    brier = float(np.mean((preds - y_true) ** 2))
    clipped = np.clip(preds, 1e-15, 1.0 - 1e-15)
    log_loss = -float(np.mean(
        y_true * np.log(clipped) + (1.0 - y_true) * np.log(1.0 - clipped)
    ))
    accuracy = float(np.mean((preds > 0.5).astype(int) == y_true))
    return {"brier": brier, "log_loss": log_loss, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2026 Kaggle March Madness inference."
    )
    parser.add_argument(
        "--n-workers", type=int, default=4,
        help="Parallel workers for XGBoost tuning (default: 4).",
    )
    parser.add_argument(
        "--n-xgb-configs", type=int, default=250,
        help="Number of XGBoost hyperparameter configs (default: 250).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()

    logger.info(
        "Settings: n_workers=%d, n_xgb_configs=%d",
        args.n_workers, args.n_xgb_configs,
    )

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    logger.info("Loading datasets...")
    df_hist = pd.read_parquet(Path("data/stage2_dataset.parquet"))
    df_inf = pd.read_parquet(Path("data/stage2_inference_2026.parquet"))
    df_sample = pd.read_csv(Path("data/SampleSubmissionStage2.csv"))

    logger.info(
        "Historical: %d rows x %d cols | Inference: %d rows x %d cols | "
        "Submission template: %d rows",
        *df_hist.shape, *df_inf.shape, len(df_sample),
    )

    # ------------------------------------------------------------------
    # 2. Split historical data
    # ------------------------------------------------------------------
    train, val = _split_train_val(df_hist)
    trainval = pd.concat([train, val], ignore_index=True)

    # Augmented datasets for training.
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)

    y_train_aug = train_aug["target_a_wins"].to_numpy()
    y_val = val["target_a_wins"].to_numpy()
    y_trainval_aug = trainval_aug["target_a_wins"].to_numpy()
    y_trainval = trainval["target_a_wins"].to_numpy()

    # Storage for per-model 2026 predictions.
    model_predictions: dict[str, np.ndarray] = {}

    # ==================================================================
    # 3. LGBM INCREASED
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: lgbm_increased")
    logger.info("=" * 60)

    lgbm_t0 = time.time()

    # Restrict columns (same approach as holdout eval).
    keep = set(_INCREASED_FEATURE_SET_COLS) | set(_METADATA_COLS) | {"target_a_wins"}
    train_lgbm = train[[c for c in train.columns if c in keep]].copy()
    val_lgbm = val[[c for c in val.columns if c in keep]].copy()
    trainval_lgbm = trainval[[c for c in trainval.columns if c in keep]].copy()
    trainval_aug_lgbm = _augment_with_swap(trainval_lgbm)
    train_aug_lgbm = _augment_with_swap(train_lgbm)

    lgbm_model = LightGBMBenchmark(random_state=42)
    lgbm_model.get_feature_cols(train_lgbm)

    X_train_aug_lgbm = lgbm_model.prepare_X(train_aug_lgbm)
    X_val_lgbm = lgbm_model.prepare_X(val_lgbm)
    y_train_aug_lgbm = train_aug_lgbm["target_a_wins"].to_numpy()
    y_val_lgbm = val_lgbm["target_a_wins"].to_numpy()

    # Tune.
    lgbm_best = lgbm_model.tune(
        X_train_aug_lgbm, y_train_aug_lgbm, X_val_lgbm, y_val_lgbm,
    )
    logger.info("lgbm_increased best params: %s", lgbm_best)

    # Retrain on augmented trainval.
    X_trainval_aug_lgbm = lgbm_model.prepare_X(trainval_aug_lgbm)
    y_trainval_aug_lgbm = trainval_aug_lgbm["target_a_wins"].to_numpy()
    lgbm_model.fit(X_trainval_aug_lgbm, y_trainval_aug_lgbm, params=lgbm_best)

    # In-sample sanity check.
    X_trainval_lgbm = lgbm_model.prepare_X(trainval_lgbm)
    y_trainval_lgbm_arr = trainval_lgbm["target_a_wins"].to_numpy()
    insample = _compute_metrics(lgbm_model.predict_proba(X_trainval_lgbm), y_trainval_lgbm_arr)
    logger.info("lgbm_increased in-sample — Brier: %.4f  Acc: %.4f", insample["brier"], insample["accuracy"])

    # 2026 inference with augmented averaging.
    inf_lgbm = df_inf[[c for c in df_inf.columns if c in keep]].copy()
    model_predictions["lgbm_increased"] = _augmented_avg_predictions(
        lgbm_model, inf_lgbm, lgbm_model.prepare_X,
    )
    logger.info(
        "lgbm_increased 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f (%.1fs)",
        model_predictions["lgbm_increased"].mean(),
        model_predictions["lgbm_increased"].std(),
        model_predictions["lgbm_increased"].min(),
        model_predictions["lgbm_increased"].max(),
        time.time() - lgbm_t0,
    )

    # ==================================================================
    # 4. LOGREG INCREASED
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: logreg_increased")
    logger.info("=" * 60)

    logreg_t0 = time.time()

    logreg_model = LogisticRegressionBenchmark(
        feature_cols=list(_INCREASED_FEATURE_SET_COLS),
        nan_strategy="median",
        param_grid=_LOGREG_FULL_PARAM_GRID,
        random_state=42,
    )
    logreg_model.get_feature_cols(train)
    logreg_model.fit_imputer(trainval)

    X_train_aug_lr = logreg_model.prepare_X(train_aug)
    X_val_lr = logreg_model.prepare_X(val)

    # Tune.
    logreg_best = logreg_model.tune(X_train_aug_lr, y_train_aug, X_val_lr, y_val)
    logger.info("logreg_increased best params: %s", logreg_best)

    # Retrain on augmented trainval.
    X_trainval_aug_lr = logreg_model.prepare_X(trainval_aug)
    logreg_model.fit(X_trainval_aug_lr, y_trainval_aug, params=logreg_best)

    # In-sample sanity check.
    X_trainval_lr = logreg_model.prepare_X(trainval)
    insample = _compute_metrics(logreg_model.predict_proba(X_trainval_lr), y_trainval)
    logger.info("logreg_increased in-sample — Brier: %.4f  Acc: %.4f", insample["brier"], insample["accuracy"])

    # 2026 inference with augmented averaging.
    model_predictions["logreg_increased"] = _augmented_avg_predictions(
        logreg_model, df_inf, logreg_model.prepare_X,
    )
    logger.info(
        "logreg_increased 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f (%.1fs)",
        model_predictions["logreg_increased"].mean(),
        model_predictions["logreg_increased"].std(),
        model_predictions["logreg_increased"].min(),
        model_predictions["logreg_increased"].max(),
        time.time() - logreg_t0,
    )

    # ==================================================================
    # 5. RESIDUAL BOOSTED
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: residual_boosted")
    logger.info("=" * 60)

    resid_t0 = time.time()

    resid_model = ResidualBoostedModel(random_state=42, n_search_iter=40)
    resid_model.get_feature_cols(train)
    resid_model.fit_imputer(trainval)

    X_train_aug_rb = resid_model.prepare_X(train_aug)
    X_val_rb = resid_model.prepare_X(val)

    # Tune.
    resid_best = resid_model.tune(X_train_aug_rb, y_train_aug, X_val_rb, y_val)
    logger.info("residual_boosted best params: %s", resid_best)

    # Retrain on augmented trainval.
    X_trainval_aug_rb = resid_model.prepare_X(trainval_aug)
    resid_model.fit(X_trainval_aug_rb, y_trainval_aug, params=resid_best)

    # In-sample sanity check.
    X_trainval_rb = resid_model.prepare_X(trainval)
    insample = _compute_metrics(resid_model.predict_proba(X_trainval_rb), y_trainval)
    logger.info("residual_boosted in-sample — Brier: %.4f  Acc: %.4f", insample["brier"], insample["accuracy"])

    # 2026 inference with augmented averaging.
    model_predictions["residual_boosted"] = _augmented_avg_predictions(
        resid_model, df_inf, resid_model.prepare_X,
    )
    logger.info(
        "residual_boosted 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f (%.1fs)",
        model_predictions["residual_boosted"].mean(),
        model_predictions["residual_boosted"].std(),
        model_predictions["residual_boosted"].min(),
        model_predictions["residual_boosted"].max(),
        time.time() - resid_t0,
    )

    # ==================================================================
    # 6. XGBOOST
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: xgboost (%d configs)", args.n_xgb_configs)
    logger.info("=" * 60)

    xgb_t0 = time.time()

    xgb_model = XGBoostBenchmark(
        random_state=42,
        n_search_iter=args.n_xgb_configs,
        n_tune_workers=args.n_workers,
    )
    xgb_model.get_feature_cols(train)

    X_train_aug_xgb = xgb_model.prepare_X(train_aug)
    X_val_xgb = xgb_model.prepare_X(val)

    # Tune (uses top-10 median internally).
    xgb_best = xgb_model.tune(X_train_aug_xgb, y_train_aug, X_val_xgb, y_val)
    logger.info("xgboost best params: %s", xgb_best)

    # Retrain on augmented trainval with fixed params (no early stopping).
    xgb_final = XGBoostBenchmark(random_state=42)
    xgb_final.get_feature_cols(trainval)

    X_trainval_aug_xgb = xgb_final.prepare_X(trainval_aug)
    xgb_final.fit(X_trainval_aug_xgb, y_trainval_aug, params=xgb_best)

    # In-sample sanity check.
    X_trainval_xgb = xgb_final.prepare_X(trainval)
    insample = _compute_metrics(xgb_final.predict_proba(X_trainval_xgb), y_trainval)
    logger.info("xgboost in-sample — Brier: %.4f  Acc: %.4f", insample["brier"], insample["accuracy"])

    # 2026 inference with augmented averaging.
    model_predictions["xgboost"] = _augmented_avg_predictions(
        xgb_final, df_inf, xgb_final.prepare_X,
    )
    logger.info(
        "xgboost 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f (%.1fs)",
        model_predictions["xgboost"].mean(),
        model_predictions["xgboost"].std(),
        model_predictions["xgboost"].min(),
        model_predictions["xgboost"].max(),
        time.time() - xgb_t0,
    )

    # ==================================================================
    # 7. ENSEMBLE & SUBMISSION
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Building ensemble and writing submission")
    logger.info("=" * 60)

    # Average across all 4 models.
    all_preds = np.stack(list(model_predictions.values()), axis=0)
    ensemble_preds = np.mean(all_preds, axis=0)

    # Clamp to [0.001, 0.999].
    ensemble_preds = np.clip(ensemble_preds, 0.001, 0.999)

    logger.info(
        "Ensemble preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f",
        ensemble_preds.mean(), ensemble_preds.std(),
        ensemble_preds.min(), ensemble_preds.max(),
    )

    # Build ID column from inference dataset to match sample submission.
    inf_ids = (
        df_inf["Season"].astype(int).astype(str)
        + "_"
        + df_inf["TeamA"].astype(int).astype(str)
        + "_"
        + df_inf["TeamB"].astype(int).astype(str)
    )

    submission = pd.DataFrame({"ID": inf_ids, "Pred": ensemble_preds})

    # Verify alignment with sample submission.
    assert len(submission) == len(df_sample), (
        f"Row count mismatch: {len(submission)} vs {len(df_sample)}"
    )

    sample_ids = set(df_sample["ID"].tolist())
    sub_ids = set(submission["ID"].tolist())
    missing = sample_ids - sub_ids
    extra = sub_ids - sample_ids
    assert not missing, f"Missing {len(missing)} IDs from sample submission"
    assert not extra, f"Extra {len(extra)} IDs not in sample submission"

    # Sort to match sample submission order.
    submission = submission.set_index("ID").loc[df_sample["ID"]].reset_index()

    submission.to_csv(_OUTPUT_CSV, index=False)
    logger.info("Submission written to %s (%d rows)", _OUTPUT_CSV, len(submission))

    # Final summary.
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Inference failed!")
        sys.exit(1)
