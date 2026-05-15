"""Train the MAE point-differential model (Huber linear + RF residual).

Runs two phases:
  Phase 1: Tune hyperparameters on augmented train → non-augmented val
           (scored on MAE).  Select median-of-top-5 params.
  Phase 2: Retrain best config on augmented train+val, evaluate on
           non-augmented train+val (in-sample) and non-augmented test
           (out-of-sample).  Write results to mae_analytics/analytics.txt.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_mae_point_diff.py [--n-configs 40]

Outputs:
    src/stage_2_models/mae_analytics/analytics.txt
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
    DataSplitter,
    _INCREASED_FEATURE_SET_COLS,
)
from src.stage_2_models.mae_point_diff.model import MAEPointDiffModel  # noqa: E402
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to get point differential.

    Parameters
    ----------
    df : DataFrame
        Stage 2 dataset with Season, DayNum, TeamA, TeamB columns.

    Returns
    -------
    DataFrame
        Input with an added ``point_diff`` column (TeamA score − TeamB score).
    """
    m_path = Path("data/MNCAATourneyCompactResults.csv")
    w_path = Path("data/WNCAATourneyCompactResults.csv")
    m_tourney = pd.read_csv(m_path)
    w_tourney = pd.read_csv(w_path)
    tourney = pd.concat([m_tourney, w_tourney], ignore_index=True)

    tourney["TeamA"] = tourney[["WTeamID", "LTeamID"]].min(axis=1)
    tourney["TeamB"] = tourney[["WTeamID", "LTeamID"]].max(axis=1)
    tourney["point_diff"] = np.where(
        tourney["WTeamID"] == tourney["TeamA"],
        tourney["WScore"] - tourney["LScore"],
        tourney["LScore"] - tourney["WScore"],
    )

    merge_cols = ["Season", "DayNum", "TeamA", "TeamB"]
    df = df.merge(
        tourney[merge_cols + ["point_diff"]],
        on=merge_cols,
        how="left",
    )

    n_missing = df["point_diff"].isna().sum()
    if n_missing > 0:
        logger.warning("%d rows could not be matched to tournament results", n_missing)
        df = df.dropna(subset=["point_diff"]).reset_index(drop=True)

    return df


def _augment_with_swap(df: pd.DataFrame) -> pd.DataFrame:
    """Augment by appending A/B-swapped copies of all rows.

    Negates ``point_diff`` in swapped rows so that the sign convention
    (TeamA − TeamB) is maintained after swapping.
    """
    swapped = _build_swapped_df(df)
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()
    return pd.concat([df, swapped], ignore_index=True)


# ---------------------------------------------------------------------------
# Analytics writer
# ---------------------------------------------------------------------------

_ANALYTICS_HEADER: str = (
    f"{'Model':<25}{'Split':<14}{'# Regr':>8}"
    f"{'MAE':>12}{'MSE':>14}{'Accuracy':>12}\n"
    f"{'-' * 85}\n"
)


def _save_mae_analytics(
    analytics_path: Path,
    model_name: str,
    model: MAEPointDiffModel,
    X_in_sample: np.ndarray,
    y_in_sample: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_regressors: int,
) -> None:
    """Write MAE analytics to the analytics file."""
    # Ensure file has header
    if not analytics_path.exists() or analytics_path.stat().st_size == 0:
        analytics_path.write_text(_ANALYTICS_HEADER)

    in_mae = model.mae(X_in_sample, y_in_sample)
    in_mse = model.mse(X_in_sample, y_in_sample)
    in_acc = model.accuracy(X_in_sample, y_in_sample)

    test_mae = model.mae(X_test, y_test)
    test_mse = model.mse(X_test, y_test)
    test_acc = model.accuracy(X_test, y_test)

    with analytics_path.open("a") as f:
        f.write(
            f"{model_name:<25}{'in_sample':<14}{n_regressors:>8}"
            f"{in_mae:>12.4f}{in_mse:>14.4f}{in_acc:>12.4f}\n"
        )
        f.write(
            f"{model_name:<25}{'test':<14}{n_regressors:>8}"
            f"{test_mae:>12.4f}{test_mse:>14.4f}{test_acc:>12.4f}\n"
        )

    logger.info(
        "%s — In-sample: MAE=%.4f MSE=%.4f Acc=%.4f | "
        "Test: MAE=%.4f MSE=%.4f Acc=%.4f",
        model_name, in_mae, in_mse, in_acc,
        test_mae, test_mse, test_acc,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MAE point-differential model (Huber LR + RF residual).",
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=40,
        help="Number of random HP configs to evaluate (default: 40).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()

    logger.info("Settings: n_configs=%d", args.n_configs)

    # ------------------------------------------------------------------
    # 1. Load and prepare data
    # ------------------------------------------------------------------
    data_path = Path("data/stage2_dataset.parquet")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("Dataset shape: %d rows x %d columns", *df.shape)

    df = _add_point_diff(df)
    logger.info("After adding point_diff: %d rows", len(df))

    # ------------------------------------------------------------------
    # 2. Split data
    # ------------------------------------------------------------------
    splitter = DataSplitter()
    train, val, test = splitter.split(df)
    trainval = pd.concat([train, val], ignore_index=True)
    logger.info(
        "Splits — train: %d | val: %d | test: %d | train+val: %d",
        len(train), len(val), len(test), len(trainval),
    )

    analytics_dir = Path("src/stage_2_models/mae_analytics")
    analytics_dir.mkdir(parents=True, exist_ok=True)
    analytics_path = analytics_dir / "analytics.txt"

    # Clear previous mae_point_diff entries
    if analytics_path.exists():
        lines = analytics_path.read_text().splitlines(keepends=True)
        lines = [ln for ln in lines if not ln.startswith("mae_residual_boosted_pd")]
        analytics_path.write_text("".join(lines))

    # ------------------------------------------------------------------
    # 3. Augment training data
    # ------------------------------------------------------------------
    train_aug = _augment_with_swap(train)
    logger.info("Augmented train: %d -> %d rows", len(train), len(train_aug))

    # ==================================================================
    # PHASE 1: Tune on augmented train → non-augmented val
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning (%d configs)", args.n_configs)
    logger.info("=" * 60)

    model = MAEPointDiffModel(
        random_state=42,
        n_search_iter=args.n_configs,
    )
    feature_cols = model.get_feature_cols(train)
    model.fit_imputer(train)
    logger.info("Using %d feature columns", len(feature_cols))

    X_train_aug = model.prepare_X(train_aug)
    y_train_aug = train_aug["point_diff"].to_numpy(dtype=np.float64)
    X_val = model.prepare_X(val)
    y_val = val["point_diff"].to_numpy(dtype=np.float64)
    X_train = model.prepare_X(train)
    y_train = train["point_diff"].to_numpy(dtype=np.float64)

    best_params = model.tune(X_train_aug, y_train_aug, X_val, y_val)

    # Refit on augmented train with best params
    model.fit(X_train_aug, y_train_aug, params=best_params)

    logger.info(
        "MAEPointDiff Phase 1 — Train MAE: %.4f | Val MAE: %.4f",
        model.mae(X_train, y_train),
        model.mae(X_val, y_val),
    )

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs)", phase1_elapsed)

    # ==================================================================
    # PHASE 2: Retrain on augmented train+val, evaluate on test
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Retrain on augmented train+val, eval on test")
    logger.info("=" * 60)

    trainval_aug = _augment_with_swap(trainval)
    y_trainval_aug = trainval_aug["point_diff"].to_numpy(dtype=np.float64)
    logger.info(
        "Augmented train+val: %d -> %d rows", len(trainval), len(trainval_aug),
    )

    model_final = MAEPointDiffModel(random_state=42)
    model_final.get_feature_cols(trainval)
    model_final.fit_imputer(trainval)

    X_trainval_aug = model_final.prepare_X(trainval_aug)
    X_trainval = model_final.prepare_X(trainval)
    y_trainval = trainval["point_diff"].to_numpy(dtype=np.float64)
    X_test = model_final.prepare_X(test)
    y_test = test["point_diff"].to_numpy(dtype=np.float64)

    model_final.fit(X_trainval_aug, y_trainval_aug, params=best_params)

    logger.info(
        "MAEPointDiff Phase 2 — In-sample MAE: %.4f | Test MAE: %.4f",
        model_final.mae(X_trainval, y_trainval),
        model_final.mae(X_test, y_test),
    )

    # Write analytics
    _save_mae_analytics(
        analytics_path,
        "mae_residual_boosted_pd",
        model_final,
        X_trainval, y_trainval,
        X_test, y_test,
        n_regressors=len(feature_cols),
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Best params: %s", best_params)
    logger.info("Test MAE: %.4f", model_final.mae(X_test, y_test))
    logger.info("All analytics saved to %s", analytics_path)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("MAE point-diff training failed!")
        sys.exit(1)
