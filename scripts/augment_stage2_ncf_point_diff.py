"""Augment the existing Stage 2 dataset with NCF point-differential features.

Trains the NCF point-differential model for each (gender, season) in the
existing parquet, extracts the 3 prediction features per row, and saves the
augmented dataset back to the same file.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
      python scripts/augment_stage2_ncf_point_diff.py
"""

import logging
import sys
import time

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

from src.data_loading import MarchMadnessData  # noqa: E402
from src.models.neural_collaborative_filtering_point_differential import (  # noqa: E402
    NeuralCFPointDiffResult,
    train_neural_cf_point_differential,
)

logger = logging.getLogger(__name__)

PARQUET_PATH = "data/stage2_dataset.parquet"
_GENDER_MAP = {0: "M", 1: "W"}
_NAN_FEATURES = {
    "ncf_pd_predicted_diff": np.nan,
    "ncf_pd_predicted_diff_reverse": np.nan,
    "ncf_pd_predicted_diff_avg": np.nan,
}


def main() -> None:
    start = time.time()

    # 1. Load existing dataset.
    df = pd.read_parquet(PARQUET_PATH)
    n_rows, n_cols_orig = df.shape
    logger.info("Loaded %s: %d rows × %d columns.", PARQUET_PATH, n_rows, n_cols_orig)

    # Drop existing NCF PD columns if re-running.
    for col in _NAN_FEATURES:
        if col in df.columns:
            df = df.drop(columns=[col])
            logger.info("Dropped existing column '%s' for re-computation.", col)

    # 2. Load data for model training.
    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    # 3. Identify unique (gender, season) groups.
    df["_gender_str"] = df["ctx_gender"].map(_GENDER_MAP)
    groups = df.groupby(["_gender_str", "Season"]).groups
    logger.info("Found %d (gender, season) groups to process.", len(groups))

    # Pre-allocate feature columns.
    for col in _NAN_FEATURES:
        df[col] = np.nan

    # 4. Train model per group and extract features.
    n_groups = len(groups)
    for i, (gender_season, idx) in enumerate(sorted(groups.items()), 1):
        gender, season = gender_season
        group_start = time.time()

        try:
            result: NeuralCFPointDiffResult = train_neural_cf_point_differential(
                gender=gender, season=season, data=loader
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "  [%d/%d] %s/%d: training failed (%s) — filling NaN.",
                i, n_groups, gender, season, exc,
            )
            continue

        # Extract features for each row in this group.
        n_ok = 0
        n_fail = 0
        for row_idx in idx:
            team_a = int(df.at[row_idx, "TeamA"])
            team_b = int(df.at[row_idx, "TeamB"])
            try:
                feats = result.get_prediction_features(team_a, team_b)
                for col, val in feats.items():
                    df.at[row_idx, col] = val
                n_ok += 1
            except (KeyError, ValueError):
                n_fail += 1

        elapsed = time.time() - group_start
        logger.info(
            "  [%d/%d] %s/%d: k=%d, sign_acc=%.3f, %d/%d rows OK (%.1fs)",
            i, n_groups, gender, season,
            result.champion_k, result.val_sign_accuracy,
            n_ok, n_ok + n_fail, elapsed,
        )

    # Clean up temp column.
    df = df.drop(columns=["_gender_str"])

    # 5. Summary.
    logger.info("=" * 60)
    logger.info("Augmented shape: %d rows × %d columns (was %d columns).",
                len(df), len(df.columns), n_cols_orig)
    for col in _NAN_FEATURES:
        nan_pct = df[col].isna().mean() * 100
        logger.info("  %-40s NaN: %.1f%%", col, nan_pct)

    # Antisymmetry check.
    valid = df["ncf_pd_predicted_diff"].notna()
    if valid.any():
        sym_err = (
            df.loc[valid, "ncf_pd_predicted_diff"]
            + df.loc[valid, "ncf_pd_predicted_diff_reverse"]
        ).abs()
        logger.info("  Antisymmetry mean error: %.4f", sym_err.mean())

    # 6. Save.
    df.to_parquet(PARQUET_PATH, index=False)
    total_elapsed = time.time() - start
    logger.info("Saved to %s (%.1f minutes total).", PARQUET_PATH, total_elapsed / 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Augmentation failed!")
        sys.exit(1)
