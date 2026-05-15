"""Ad-hoc holdout evaluation for the Franken-Normal Quantile GBT only.

Runs the Franken-Normal Quantile GBT through the same holdout evaluation
pipeline as run_holdout_evaluation.py (same data split, same augmentation,
same metrics) and appends its results to the existing results.txt file.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_franken_normal_gbt_holdout.py [--n-configs 150] [--n-workers 4]

Outputs:
    Appends to src/stage_2_models/out_of_sample_performance/results.txt
"""

from __future__ import annotations

import argparse
import itertools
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

from src.stage_2_models.benchmark_models import _INCREASED_FEATURE_SET_COLS  # noqa: E402
from src.stage_2_models.franken_normal_gbt.model import (  # noqa: E402
    FrankenNormalQuantileGBT,
)
from scripts.train_stage2_franken_normal_gbt import (  # noqa: E402
    _FrankenNormalQuantileGBTWrapper,
    _PARAM_GRID,
    _prepare_arrays,
    _select_median_config,
    _tune_in_subprocess,
    _TUNING_PATIENCE,
)
from scripts.train_stage2_custom_gbt import _add_point_diff  # noqa: E402
from scripts.run_holdout_evaluation import (  # noqa: E402
    _augment_with_swap_gbt,
    _augmented_avg_predictions_gbt,
    _compute_metrics,
    _split_holdout_data,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_DIR = Path("src/stage_2_models/out_of_sample_performance")
_MODEL_NAME = "franken_normal_gbt"
_SEED = 44


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _append_results_to_file(
    new_results: list[dict],
    output_path: Path,
) -> None:
    """Append new result rows to existing results.txt.

    Reads existing file, removes any previous rows for the same model name,
    and appends the new rows.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_lines: list[str] = []
    if output_path.exists():
        existing_lines = output_path.read_text().splitlines()

    # Remove previous entries for this model (if re-running).
    filtered = [
        ln for ln in existing_lines
        if not ln.startswith(_MODEL_NAME)
    ]

    # Format new rows in the same style as _write_results.
    new_lines: list[str] = []
    for r in new_results:
        new_lines.append(
            f"{r['model']:<35}{r['split']:<20}"
            f"{r['brier']:>10.6f}{r['log_loss']:>12.6f}{r['accuracy']:>10.4f}"
        )

    all_lines = filtered + new_lines
    output_path.write_text("\n".join(all_lines) + "\n")
    logger.info("Results appended to %s (%d new rows)", output_path, len(new_lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ad-hoc holdout evaluation for the Franken-Normal Quantile GBT."
    )
    parser.add_argument(
        "--n-configs", type=int, default=150,
        help="Number of HP configs for tuning (default: 150).",
    )
    parser.add_argument(
        "--n-workers", type=int, default=4,
        help="Number of parallel workers for tuning (default: 4).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()

    logger.info(
        "Franken-Normal GBT holdout evaluation — n_configs=%d, n_workers=%d",
        args.n_configs, args.n_workers,
    )

    # ------------------------------------------------------------------
    # 1. Load and split data (same split as run_holdout_evaluation.py)
    # ------------------------------------------------------------------
    data_path = Path("data/stage2_dataset.parquet")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    df = _add_point_diff(df)
    logger.info("Dataset: %d rows", len(df))

    train, val, holdout_2024, holdout_2025 = _split_holdout_data(df)
    trainval = pd.concat([train, val], ignore_index=True)
    logger.info(
        "Splits — train: %d | val: %d | holdout_2024: %d | holdout_2025: %d",
        len(train), len(val), len(holdout_2024), len(holdout_2025),
    )

    feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # ------------------------------------------------------------------
    # 2. Prepare augmented data
    # ------------------------------------------------------------------
    train_aug = _augment_with_swap_gbt(train)
    trainval_aug = _augment_with_swap_gbt(trainval)

    X_train, y_train_diff, y_train_wins = _prepare_arrays(train_aug, feature_cols)
    X_val, y_val_diff, y_val_wins = _prepare_arrays(val, feature_cols)

    # ------------------------------------------------------------------
    # 3. Hyperparameter tuning (subprocess parallel)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 1: Hyperparameter tuning (%d configs, %d workers)",
                args.n_configs, args.n_workers)
    logger.info("=" * 60)

    rng = np.random.RandomState(_SEED)
    all_keys = list(_PARAM_GRID.keys())
    all_values = list(_PARAM_GRID.values())
    full_grid = list(itertools.product(*all_values))
    sample_idx = rng.choice(
        len(full_grid),
        size=min(args.n_configs, len(full_grid)),
        replace=False,
    )
    configs = [dict(zip(all_keys, full_grid[i])) for i in sample_idx]
    logger.info("Sampled %d configs from grid of %d", len(configs), len(full_grid))

    results = _tune_in_subprocess(
        configs,
        X_train, y_train_diff, y_train_wins,
        X_val, y_val_diff, y_val_wins,
        n_original_rows=len(train),
        tuning_patience=_TUNING_PATIENCE,
        n_workers=args.n_workers,
    )

    # Select median config from top-10 (ranked by val_quantile_loss).
    median_config = _select_median_config(results, top_k=10)
    median_n_estimators = median_config.pop("n_estimators")

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs)", phase1_elapsed)
    logger.info("Median config: %s", median_config)
    logger.info("Median n_estimators: %d", median_n_estimators)

    # ------------------------------------------------------------------
    # 4. Retrain on augmented train+val
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 2: Retrain on train+val (n_estimators=%d)", median_n_estimators)
    logger.info("=" * 60)

    X_trainval, y_trainval_diff, y_trainval_wins = _prepare_arrays(
        trainval_aug, feature_cols,
    )

    retrain_config = dict(median_config)
    retrain_config["n_estimators"] = median_n_estimators

    model_final = FrankenNormalQuantileGBT(
        **retrain_config,
        random_state=42,
        patience=median_n_estimators,  # effectively no early stopping
    )
    model_final.fit(
        X_trainval, y_trainval_diff, y_trainval_wins,
        n_original_rows=len(trainval),
    )

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 3: Evaluation")
    logger.info("=" * 60)

    wrapper = _FrankenNormalQuantileGBTWrapper(model_final)
    new_results: list[dict] = []

    # Non-augmented evaluation.
    X_trainval_eval, _, y_trainval_wins_eval = _prepare_arrays(trainval, feature_cols)
    X_h24, _, y_h24_wins = _prepare_arrays(holdout_2024, feature_cols)
    X_h25, _, y_h25_wins = _prepare_arrays(holdout_2025, feature_cols)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval, y_trainval_wins_eval),
        ("holdout_2024", X_h24, y_h24_wins),
        ("holdout_2025", X_h25, y_h25_wins),
    ]:
        preds = wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        new_results.append({"model": _MODEL_NAME, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            _MODEL_NAME, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins),
        ("holdout_2025_aug", holdout_2025, y_h25_wins),
    ]:
        avg_preds = _augmented_avg_predictions_gbt(
            wrapper, holdout_df, feature_cols,
        )
        metrics = _compute_metrics(avg_preds, y_true)
        new_results.append({"model": _MODEL_NAME, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            _MODEL_NAME, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # ------------------------------------------------------------------
    # 6. Append results to existing file
    # ------------------------------------------------------------------
    results_path = _OUTPUT_DIR / "results.txt"
    _append_results_to_file(new_results, results_path)

    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Median config: %s", median_config)
    logger.info("Median n_estimators: %d", median_n_estimators)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Franken-Normal GBT holdout evaluation failed!")
        sys.exit(1)
