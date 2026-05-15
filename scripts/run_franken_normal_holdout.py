"""Ad-hoc holdout evaluation for the Franken-Normal MLP only.

Runs the Franken-Normal MLP through the same holdout evaluation pipeline as
run_holdout_evaluation.py (same data split, same augmentation, same metrics)
and appends its results to the existing results.txt file.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_franken_normal_holdout.py [--n-configs 30]

Outputs:
    Appends to src/stage_2_models/out_of_sample_performance/results.txt
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

from src.stage_2_models.benchmark_models import _INCREASED_FEATURE_SET_COLS  # noqa: E402
from src.stage_2_models.franken_normal_mlp.model import FrankenNormalMLP  # noqa: E402
from src.stage_2_models.franken_normal_mlp.training import (  # noqa: E402
    FeaturePreprocessor,
    FrankenNormalTrainer,
)
from scripts.train_stage2_custom_gbt import _add_point_diff  # noqa: E402
from scripts.train_stage2_franken_normal_mlp import (  # noqa: E402
    _FrankenMLPWrapper,
    _PARAM_GRID,
    _TUNING_MAX_EPOCHS,
    _TUNING_PATIENCE,
    _select_best_config,
)
from scripts.run_holdout_evaluation import (  # noqa: E402
    _augment_with_swap_gbt,
    _compute_metrics,
    _split_holdout_data,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_DIR = Path("src/stage_2_models/out_of_sample_performance")
_MODEL_NAME = "franken_normal_mlp"
_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_arrays(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract X, y_diff, y_wins from a DataFrame."""
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_diff = df["point_diff"].to_numpy(dtype=np.float64)
    y_wins = df["target_a_wins"].to_numpy(dtype=np.float64)
    return X, y_diff, y_wins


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
        description="Ad-hoc holdout evaluation for the Franken-Normal MLP."
    )
    parser.add_argument(
        "--n-configs", type=int, default=30,
        help="Number of HP configs for tuning (default: 30).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()
    device = torch.device("cpu")

    logger.info("Franken-Normal MLP holdout evaluation — n_configs=%d", args.n_configs)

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

    X_train_raw, y_train_diff, y_train_wins = _extract_arrays(train_aug, feature_cols)
    X_val_raw, y_val_diff, y_val_wins = _extract_arrays(val, feature_cols)

    # Fit preprocessor on augmented train, transform val.
    preproc_tune = FeaturePreprocessor()
    X_train = preproc_tune.fit_transform(X_train_raw)
    X_val = preproc_tune.transform(X_val_raw)
    input_dim = preproc_tune.effective_input_dim

    # ------------------------------------------------------------------
    # 3. Hyperparameter tuning (sequential)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 1: Hyperparameter tuning (%d configs)", args.n_configs)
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

    tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(configs, 1):
        logger.info("Config %d/%d: %s", i, len(configs), cfg)
        torch.manual_seed(_SEED)
        np.random.seed(_SEED)

        model = FrankenNormalMLP(
            input_dim=input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer = FrankenNormalTrainer(
            model=model,
            device=device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            max_epochs=_TUNING_MAX_EPOCHS,
            patience=_TUNING_PATIENCE,
        )
        result = trainer.train_with_early_stopping(
            X_train, y_train_diff, X_val, y_val_diff,
        )
        val_eval = trainer.evaluate(X_val, y_val_diff, y_val_wins)
        val_brier = val_eval["brier"]
        best_epoch = result["best_epoch"]
        logger.info("  → val_brier=%.4f  best_epoch=%d", val_brier, best_epoch)
        tune_results.append((cfg, val_brier, best_epoch))

    selected_config, median_best_epoch = _select_best_config(tune_results, top_k=5)

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs)", phase1_elapsed)

    # ------------------------------------------------------------------
    # 4. Retrain on augmented train+val
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 2: Retrain on train+val")
    logger.info("=" * 60)

    X_trainval_raw, y_trainval_diff, _ = _extract_arrays(trainval_aug, feature_cols)
    preproc_final = FeaturePreprocessor()
    X_trainval = preproc_final.fit_transform(X_trainval_raw)
    input_dim_final = preproc_final.effective_input_dim

    n_retrain_epochs = max(1, int(math.ceil(
        median_best_epoch * len(train_aug) / max(len(trainval_aug), 1)
    )))
    logger.info(
        "Retrain: %d epochs (scaled from best_epoch=%d)",
        n_retrain_epochs, median_best_epoch,
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    model_final = FrankenNormalMLP(
        input_dim=input_dim_final,
        hidden_dims=selected_config["hidden_dims"],
        dropout=selected_config["dropout"],
    )
    trainer_final = FrankenNormalTrainer(
        model=model_final,
        device=device,
        l1_lambda=selected_config["l1_lambda"],
        l2_lambda=selected_config["l2_lambda"],
        lr=selected_config["lr"],
        max_epochs=n_retrain_epochs,
    )
    trainer_final.retrain(X_trainval, y_trainval_diff, n_retrain_epochs)

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Phase 3: Evaluation")
    logger.info("=" * 60)

    wrapper = _FrankenMLPWrapper(trainer_final)
    new_results: list[dict] = []

    # Non-augmented evaluation.
    X_trainval_eval_raw, _, y_trainval_wins_eval = _extract_arrays(trainval, feature_cols)
    X_trainval_eval = preproc_final.transform(X_trainval_eval_raw)

    X_h24_raw, _, y_h24_wins = _extract_arrays(holdout_2024, feature_cols)
    X_h24 = preproc_final.transform(X_h24_raw)

    X_h25_raw, _, y_h25_wins = _extract_arrays(holdout_2025, feature_cols)
    X_h25 = preproc_final.transform(X_h25_raw)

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
        aug_df = _augment_with_swap_gbt(holdout_df)
        N_orig = len(holdout_df)
        X_aug_raw, _, _ = _extract_arrays(aug_df, feature_cols)
        X_aug_pp = preproc_final.transform(X_aug_raw)
        preds_all = wrapper.predict_proba(X_aug_pp)
        canonical_preds = preds_all[:N_orig]
        swapped_preds = 1.0 - preds_all[N_orig:]
        avg_preds = 0.5 * canonical_preds + 0.5 * swapped_preds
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
    logger.info("Selected config: %s", selected_config)
    logger.info("Retrain epochs: %d", n_retrain_epochs)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Franken-Normal MLP holdout evaluation failed!")
        sys.exit(1)
