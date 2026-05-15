"""Augment the existing Stage 2 dataset with POM (Pomeroy) ordinal ranks.

Extracts the POM ranking from Massey ordinals for each (gender, season) in
the existing parquet, attaches A_pom_rank / B_pom_rank / diff_pom_rank per
row, and saves the augmented dataset back to the same file.

Idempotent: drops existing POM columns before re-computing.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
      /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
      scripts/augment_stage2_pom.py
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
from src.features.pom_ordinal import compute_pom_ordinal  # noqa: E402

logger = logging.getLogger(__name__)

PARQUET_PATH = "data/stage2_dataset.parquet"
_GENDER_MAP = {0: "M", 1: "W"}
_POM_COLUMNS = ["A_pom_rank", "B_pom_rank", "diff_pom_rank"]


def _safe_lookup(
    idx: pd.DataFrame | None, team_id: int, col: str
) -> float:
    """Look up a value from an indexed DataFrame, returning NaN on miss."""
    if idx is None:
        return np.nan
    try:
        return float(idx.at[team_id, col])
    except KeyError:
        return np.nan


def main() -> None:
    start = time.time()

    # 1. Load existing dataset.
    df = pd.read_parquet(PARQUET_PATH)
    n_rows, n_cols_orig = df.shape
    logger.info("Loaded %s: %d rows × %d columns.", PARQUET_PATH, n_rows, n_cols_orig)

    # Drop existing POM columns if re-running.
    for col in _POM_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])
            logger.info("Dropped existing column '%s' for re-computation.", col)

    # 2. Load data for POM extraction.
    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    # 3. Identify unique (gender, season) groups.
    df["_gender_str"] = df["ctx_gender"].map(_GENDER_MAP)
    groups = df.groupby(["_gender_str", "Season"]).groups
    logger.info("Found %d (gender, season) groups to process.", len(groups))

    # Pre-allocate feature columns.
    for col in _POM_COLUMNS:
        df[col] = np.nan

    # 4. Extract POM ranks per group.
    n_groups = len(groups)
    for i, (gender_season, idx) in enumerate(sorted(groups.items()), 1):
        gender, season = gender_season
        group_start = time.time()

        pom_df = compute_pom_ordinal(season=season, gender=gender, data=loader)
        pom_idx = pom_df.set_index("TeamID") if not pom_df.empty else None

        n_ok = 0
        for row_idx in idx:
            team_a = int(df.at[row_idx, "TeamA"])
            team_b = int(df.at[row_idx, "TeamB"])

            a_pom = _safe_lookup(pom_idx, team_a, "pom_rank")
            b_pom = _safe_lookup(pom_idx, team_b, "pom_rank")

            df.at[row_idx, "A_pom_rank"] = a_pom
            df.at[row_idx, "B_pom_rank"] = b_pom

            if not np.isnan(a_pom) and not np.isnan(b_pom):
                df.at[row_idx, "diff_pom_rank"] = a_pom - b_pom
                n_ok += 1

        elapsed = time.time() - group_start
        n_total = len(idx)
        logger.info(
            "  [%d/%d] %s/%d: %d/%d rows with POM data (%.1fs)",
            i, n_groups, gender, season, n_ok, n_total, elapsed,
        )

    # Clean up temp column.
    df = df.drop(columns=["_gender_str"])

    # 5. Summary.
    logger.info("=" * 60)
    logger.info(
        "Augmented shape: %d rows × %d columns (was %d columns).",
        len(df), len(df.columns), n_cols_orig,
    )
    for col in _POM_COLUMNS:
        nan_pct = df[col].isna().mean() * 100
        logger.info("  %-30s NaN: %.1f%%", col, nan_pct)

    # Sanity: POM values should be positive where present.
    valid = df["A_pom_rank"].notna()
    if valid.any():
        a_min = df.loc[valid, "A_pom_rank"].min()
        a_max = df.loc[valid, "A_pom_rank"].max()
        logger.info("  A_pom_rank range: %.0f – %.0f", a_min, a_max)

    # 6. Save.
    df.to_parquet(PARQUET_PATH, index=False)
    total_elapsed = time.time() - start
    logger.info("Saved to %s (%.1f seconds total).", PARQUET_PATH, total_elapsed)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Augmentation failed!")
        sys.exit(1)
