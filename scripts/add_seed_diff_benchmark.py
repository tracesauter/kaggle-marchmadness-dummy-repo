"""Add seed-diff-by-gender benchmark to point-differential results.

Computes mean point differential grouped by (ctx_gender, seed_diff) from
the train+val data, then uses those group means as predictions for all
evaluation splits.  Appends results to the existing results.txt file.

This is a summary-statistics benchmark — no model is trained.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/add_seed_diff_benchmark.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# Reuse helpers from the holdout evaluation script
from scripts.run_holdout_evaluation_point_diff import (  # noqa: E402
    _add_point_diff,
    _augment_with_swap,
    _compute_pd_metrics,
    _split_holdout_data,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_PATH = Path(
    "src/stage_2_models/out_of_sample_point_differential_performance/results.txt"
)
_MODEL_NAME = "seed_diff_group_mean"


# ---------------------------------------------------------------------------
# Benchmark logic
# ---------------------------------------------------------------------------


def _build_lookup(
    trainval: pd.DataFrame,
) -> pd.DataFrame:
    """Group by (ctx_gender, seed_diff) → mean point_diff."""
    lookup = (
        trainval.groupby(["ctx_gender", "seed_diff"])["point_diff"]
        .mean()
        .reset_index()
        .rename(columns={"point_diff": "pred_point_diff"})
    )
    logger.info("Lookup table: %d groups", len(lookup))
    return lookup


def _predict_from_lookup(
    df: pd.DataFrame,
    lookup: pd.DataFrame,
) -> np.ndarray:
    """Look up predicted point_diff for each row based on (ctx_gender, seed_diff).

    Rows with no matching group (unseen seed_diff) get prediction 0.0.
    """
    merged = df.merge(lookup, on=["ctx_gender", "seed_diff"], how="left")
    preds = merged["pred_point_diff"].fillna(0.0).to_numpy(dtype=np.float64)
    n_missing = merged["pred_point_diff"].isna().sum()
    if n_missing > 0:
        logger.warning("%d rows had no matching seed_diff group → defaulting to 0.0", n_missing)
    return preds


def _augmented_avg_predict(
    df: pd.DataFrame,
    lookup: pd.DataFrame,
) -> np.ndarray:
    """Augmented averaging for the seed-diff benchmark.

    Swap A/B, look up predictions for both orientations, negate swapped
    predictions, and average.
    """
    aug_df = _augment_with_swap(df)
    N = len(df)
    preds_all = _predict_from_lookup(aug_df, lookup)
    canonical = preds_all[:N]
    swapped = -preds_all[N:]  # negate for point differential
    return 0.5 * canonical + 0.5 * swapped


# ---------------------------------------------------------------------------
# Results writer
# ---------------------------------------------------------------------------


def _append_results(
    results: list[tuple[str, str, dict[str, float]]],
) -> None:
    """Append benchmark rows to results.txt."""
    with _OUTPUT_PATH.open("a") as f:
        for model_name, split_name, metrics in results:
            f.write(
                f"{model_name:<35}{split_name:<22}"
                f"{metrics['mae']:>10.4f}"
                f"{metrics['mse']:>14.4f}"
                f"{metrics['accuracy']:>10.4f}\n"
            )
    logger.info("Appended %d rows to %s", len(results), _OUTPUT_PATH)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # Load and prepare data
    data_path = Path("data/stage2_dataset.parquet")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    df = _add_point_diff(df)
    logger.info("Dataset with point_diff: %d rows", len(df))

    # Split
    train, val, holdout_2024, holdout_2025 = _split_holdout_data(df)
    trainval = pd.concat([train, val], ignore_index=True)
    logger.info(
        "Splits — train+val: %d | holdout_2024: %d | holdout_2025: %d",
        len(trainval), len(holdout_2024), len(holdout_2025),
    )

    # Build lookup from train+val
    lookup = _build_lookup(trainval)

    # Evaluate on all splits
    splits: list[tuple[str, pd.DataFrame]] = [
        ("in_sample", trainval),
        ("holdout_2024", holdout_2024),
        ("holdout_2025", holdout_2025),
    ]

    results: list[tuple[str, str, dict[str, float]]] = []

    for split_name, split_df in splits:
        y_true = split_df["point_diff"].to_numpy(dtype=np.float64)
        preds = _predict_from_lookup(split_df, lookup)
        metrics = _compute_pd_metrics(preds, y_true)
        results.append((_MODEL_NAME, split_name, metrics))
        logger.info(
            "%s / %s — MAE=%.4f  MSE=%.4f  Acc=%.4f",
            _MODEL_NAME, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # Augmented averaging for holdout splits
    for split_name, split_df in [("holdout_2024", holdout_2024), ("holdout_2025", holdout_2025)]:
        y_true = split_df["point_diff"].to_numpy(dtype=np.float64)
        preds_aug = _augmented_avg_predict(split_df, lookup)
        metrics = _compute_pd_metrics(preds_aug, y_true)
        results.append((_MODEL_NAME, f"{split_name}_aug", metrics))
        logger.info(
            "%s / %s_aug — MAE=%.4f  MSE=%.4f  Acc=%.4f",
            _MODEL_NAME, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # Append to results file
    _append_results(results)

    logger.info("Done.")


if __name__ == "__main__":
    main()
