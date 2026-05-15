"""Holdout evaluation for the 3 MLP Stage 2 models + equal-weighted ensemble.

Evaluates:
  1. Franken-Normal MLP
  2. Unconstrained Quantile MLP
  3. MLP Fuzzy Classifier
  4. Equal-weighted ensemble (average of augmented-averaged predictions)

Each model follows:
  Phase 1: Sequential hyperparameter tuning on augmented train → non-augmented
           val with early stopping.  Select best config (top-5 median).
  Phase 2: Retrain on augmented train+val with epoch count scaled by dataset
           size ratio.
  Phase 3: Evaluate on non-augmented in-sample, holdout 2024, holdout 2025,
           and augmented-averaged holdout predictions.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_holdout_mlp_trio.py [--n-fnmlp-configs 30] \
    [--n-uqmlp-configs 30] [--n-fuzzy-configs 30]

Outputs:
    src/stage_2_models/out_of_sample_performance/mlp_trio_results.txt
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

# ---------------------------------------------------------------------------
# Imports: data utilities from existing scripts
# ---------------------------------------------------------------------------

from scripts.run_holdout_evaluation import (  # noqa: E402
    _augment_with_swap_gbt,
    _compute_metrics,
    _split_holdout_data,
    _write_results,
)
from scripts.train_stage2_custom_gbt import _add_point_diff  # noqa: E402
from src.stage_2_models.benchmark_models import (  # noqa: E402
    _INCREASED_FEATURE_SET_COLS,
)

# ---------------------------------------------------------------------------
# Imports: Franken-Normal MLP
# ---------------------------------------------------------------------------

from src.stage_2_models.franken_normal_mlp.model import FrankenNormalMLP  # noqa: E402
from src.stage_2_models.franken_normal_mlp.training import (  # noqa: E402
    FeaturePreprocessor,
    FrankenNormalTrainer,
)
from scripts.train_stage2_franken_normal_mlp import (  # noqa: E402
    _FrankenMLPWrapper,
    _PARAM_GRID as _FNMLP_PARAM_GRID,
    _select_best_config as _fnmlp_select_best_config,
    _TUNING_MAX_EPOCHS as _FNMLP_MAX_EPOCHS,
    _TUNING_PATIENCE as _FNMLP_PATIENCE,
)

# ---------------------------------------------------------------------------
# Imports: Unconstrained Quantile MLP
# ---------------------------------------------------------------------------

from src.stage_2_models.unconstrained_quantile_mlp.model import (  # noqa: E402
    UnconstrainedQuantileMLP,
)
from src.stage_2_models.unconstrained_quantile_mlp.training import (  # noqa: E402
    UnconstrainedQuantileTrainer,
)
from scripts.train_stage2_unconstrained_quantile_mlp import (  # noqa: E402
    _PARAM_GRID as _UQMLP_PARAM_GRID,
    _QuantileMLPWrapper,
    _select_best_config as _uqmlp_select_best_config,
    _TUNING_MAX_EPOCHS as _UQMLP_MAX_EPOCHS,
    _TUNING_PATIENCE as _UQMLP_PATIENCE,
)

# ---------------------------------------------------------------------------
# Imports: MLP Fuzzy Classifier
# ---------------------------------------------------------------------------

from src.stage_2_models.mlp_fuzzy_classifier.model import (  # noqa: E402
    FuzzyClassifierMLP,
)
from src.stage_2_models.mlp_fuzzy_classifier.training import (  # noqa: E402
    FuzzyClassifierTrainer,
)
from scripts.train_stage2_mlp_fuzzy_classifier import (  # noqa: E402
    _FuzzyClassifierWrapper,
    _PARAM_GRID as _FUZZY_PARAM_GRID,
    _select_best_config as _fuzzy_select_best_config,
    _TUNING_MAX_EPOCHS as _FUZZY_MAX_EPOCHS,
    _TUNING_PATIENCE as _FUZZY_PATIENCE,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_DIR = Path("src/stage_2_models/out_of_sample_performance")
_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)
_SEED: int = 42


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _mlp_extract(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract feature matrix, point differential, and win indicator."""
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_diff = df["point_diff"].to_numpy(dtype=np.float64)
    y_wins = df["target_a_wins"].to_numpy(dtype=np.float64)
    return X, y_diff, y_wins


def _mlp_aug_avg_preds(
    wrapper: object,
    holdout_df: pd.DataFrame,
    feature_cols: list[str],
    preproc: FeaturePreprocessor,
) -> np.ndarray:
    """Compute denoised predictions by averaging canonical + flipped-swapped.

    Parameters
    ----------
    wrapper : object
        Must have ``predict_proba(X) -> 1D array``.
    holdout_df : DataFrame
        Non-augmented holdout data.
    feature_cols : list[str]
        Feature column names.
    preproc : FeaturePreprocessor
        Fitted preprocessor for transforming raw features.

    Returns
    -------
    ndarray, shape (N,)
        Denoised predictions for the N original games.
    """
    aug_df = _augment_with_swap_gbt(holdout_df)
    N = len(holdout_df)
    X_raw, _, _ = _mlp_extract(aug_df, feature_cols)
    X_pp = preproc.transform(X_raw)
    preds_all = wrapper.predict_proba(X_pp)
    canonical_preds = preds_all[:N]
    swapped_preds = 1.0 - preds_all[N:]
    return 0.5 * canonical_preds + 0.5 * swapped_preds


def _compute_retrain_epochs(
    median_best_epoch: int,
    n_train_aug: int,
    n_trainval_aug: int,
) -> int:
    """Scale epoch count for retraining on larger dataset."""
    ratio = n_trainval_aug / max(n_train_aug, 1)
    return max(1, int(math.ceil(median_best_epoch / ratio)))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Holdout evaluation for 3 MLP models + ensemble.",
    )
    parser.add_argument(
        "--n-fnmlp-configs", type=int, default=30,
        help="Number of Franken-Normal MLP hyperparameter configs (default: 30).",
    )
    parser.add_argument(
        "--n-uqmlp-configs", type=int, default=30,
        help="Number of Unconstrained Quantile MLP configs (default: 30).",
    )
    parser.add_argument(
        "--n-fuzzy-configs", type=int, default=30,
        help="Number of MLP Fuzzy Classifier configs (default: 30).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()
    device = torch.device("cpu")

    logger.info(
        "Settings: n_fnmlp_configs=%d, n_uqmlp_configs=%d, n_fuzzy_configs=%d",
        args.n_fnmlp_configs, args.n_uqmlp_configs, args.n_fuzzy_configs,
    )

    # ------------------------------------------------------------------
    # 1. Load dataset and add point_diff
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
    train, val, holdout_2024, holdout_2025 = _split_holdout_data(df)
    trainval = pd.concat([train, val], ignore_index=True)

    feature_cols = [c for c in _FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # Augment datasets (shared across all 3 models).
    train_aug = _augment_with_swap_gbt(train)
    trainval_aug = _augment_with_swap_gbt(trainval)

    results: list[dict] = []

    # Ground truth arrays (shared across models).
    y_h24 = holdout_2024["target_a_wins"].to_numpy(dtype=np.float64)
    y_h25 = holdout_2025["target_a_wins"].to_numpy(dtype=np.float64)

    # Dicts to store augmented-average predictions for ensemble.
    fnmlp_aug_avg: dict[str, np.ndarray] = {}
    uqmlp_aug_avg: dict[str, np.ndarray] = {}
    fuzzy_aug_avg: dict[str, np.ndarray] = {}

    # ==================================================================
    # 3. FRANKEN-NORMAL MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: franken_normal_mlp (%d configs, top-5 median)",
        args.n_fnmlp_configs,
    )
    logger.info("=" * 60)

    fnmlp_t0 = time.time()
    fnmlp_model_name = "franken_normal_mlp"

    # Extract raw arrays.
    X_train_raw, y_train_diff, y_train_wins = _mlp_extract(train_aug, feature_cols)
    X_val_raw, y_val_diff, y_val_wins = _mlp_extract(val, feature_cols)

    # Fit preprocessor on augmented train.
    preproc_tune_fn = FeaturePreprocessor()
    X_train_fn = preproc_tune_fn.fit_transform(X_train_raw)
    X_val_fn = preproc_tune_fn.transform(X_val_raw)
    fnmlp_input_dim = preproc_tune_fn.effective_input_dim

    # Sample configs.
    rng_fn = np.random.RandomState(_SEED)
    fn_keys = list(_FNMLP_PARAM_GRID.keys())
    fn_values = list(_FNMLP_PARAM_GRID.values())
    fn_full_grid = list(itertools.product(*fn_values))
    fn_sample_idx = rng_fn.choice(
        len(fn_full_grid),
        size=min(args.n_fnmlp_configs, len(fn_full_grid)),
        replace=False,
    )
    fn_configs = [dict(zip(fn_keys, fn_full_grid[i])) for i in fn_sample_idx]
    logger.info(
        "Sampled %d FNMLP configs from grid of %d total",
        len(fn_configs), len(fn_full_grid),
    )

    # Phase 1: Tune.
    fn_tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(fn_configs, 1):
        logger.info("  FNMLP config %d/%d: %s", i, len(fn_configs), cfg)
        torch.manual_seed(_SEED)
        np.random.seed(_SEED)

        model_fn = FrankenNormalMLP(
            input_dim=fnmlp_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_fn = FrankenNormalTrainer(
            model=model_fn,
            device=device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            max_epochs=_FNMLP_MAX_EPOCHS,
            patience=_FNMLP_PATIENCE,
        )
        result_fn = trainer_fn.train_with_early_stopping(
            X_train_fn, y_train_diff, X_val_fn, y_val_diff,
        )
        val_eval = trainer_fn.evaluate(X_val_fn, y_val_diff, y_val_wins)
        val_brier = val_eval["brier"]
        best_epoch = result_fn["best_epoch"]
        logger.info("    → val_brier=%.4f  best_epoch=%d", val_brier, best_epoch)
        fn_tune_results.append((cfg, val_brier, best_epoch))

    selected_fn, median_epoch_fn = _fnmlp_select_best_config(fn_tune_results, top_k=5)
    logger.info("FNMLP selected config: %s", selected_fn)
    logger.info("FNMLP median best_epoch: %d", median_epoch_fn)

    # Phase 2: Retrain on augmented train+val.
    X_trainval_raw_fn, y_trainval_diff_fn, _ = _mlp_extract(trainval_aug, feature_cols)
    preproc_final_fn = FeaturePreprocessor()
    X_trainval_fn = preproc_final_fn.fit_transform(X_trainval_raw_fn)
    fnmlp_input_dim_final = preproc_final_fn.effective_input_dim

    n_retrain_fn = _compute_retrain_epochs(
        median_epoch_fn, len(train_aug), len(trainval_aug),
    )
    logger.info(
        "FNMLP retrain: %d epochs (scaled from %d)", n_retrain_fn, median_epoch_fn,
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    model_fn_final = FrankenNormalMLP(
        input_dim=fnmlp_input_dim_final,
        hidden_dims=selected_fn["hidden_dims"],
        dropout=selected_fn["dropout"],
    )
    trainer_fn_final = FrankenNormalTrainer(
        model=model_fn_final,
        device=device,
        l1_lambda=selected_fn["l1_lambda"],
        l2_lambda=selected_fn["l2_lambda"],
        lr=selected_fn["lr"],
        max_epochs=n_retrain_fn,
    )
    trainer_fn_final.retrain(X_trainval_fn, y_trainval_diff_fn, n_retrain_fn)

    fnmlp_wrapper = _FrankenMLPWrapper(trainer_fn_final)

    # Phase 3: Evaluate.
    X_trainval_eval_raw, _, y_trainval_wins_eval = _mlp_extract(trainval, feature_cols)
    X_trainval_eval_fn = preproc_final_fn.transform(X_trainval_eval_raw)

    X_h24_raw, _, _ = _mlp_extract(holdout_2024, feature_cols)
    X_h24_fn = preproc_final_fn.transform(X_h24_raw)

    X_h25_raw, _, _ = _mlp_extract(holdout_2025, feature_cols)
    X_h25_fn = preproc_final_fn.transform(X_h25_raw)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_fn, y_trainval_wins_eval),
        ("holdout_2024", X_h24_fn, y_h24),
        ("holdout_2025", X_h25_fn, y_h25),
    ]:
        preds = fnmlp_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": fnmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fnmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging on holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _mlp_aug_avg_preds(
            fnmlp_wrapper, holdout_df, feature_cols, preproc_final_fn,
        )
        fnmlp_aug_avg[split_name] = avg_preds
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": fnmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fnmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    fnmlp_elapsed = time.time() - fnmlp_t0
    logger.info(
        "Franken-Normal MLP complete (%.1fs / %.1f min)",
        fnmlp_elapsed, fnmlp_elapsed / 60,
    )

    # ==================================================================
    # 4. UNCONSTRAINED QUANTILE MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: unconstrained_quantile_mlp (%d configs, top-5 median)",
        args.n_uqmlp_configs,
    )
    logger.info("=" * 60)

    uqmlp_t0 = time.time()
    uqmlp_model_name = "unconstrained_quantile_mlp"

    # Reuse raw arrays from train_aug / val (same features).
    # Fit fresh preprocessor for tuning.
    preproc_tune_uq = FeaturePreprocessor()
    X_train_uq = preproc_tune_uq.fit_transform(X_train_raw)
    X_val_uq = preproc_tune_uq.transform(X_val_raw)
    uqmlp_input_dim = preproc_tune_uq.effective_input_dim

    # Sample configs.
    rng_uq = np.random.RandomState(_SEED + 1)
    uq_keys = list(_UQMLP_PARAM_GRID.keys())
    uq_values = list(_UQMLP_PARAM_GRID.values())
    uq_full_grid = list(itertools.product(*uq_values))
    uq_sample_idx = rng_uq.choice(
        len(uq_full_grid),
        size=min(args.n_uqmlp_configs, len(uq_full_grid)),
        replace=False,
    )
    uq_configs = [dict(zip(uq_keys, uq_full_grid[i])) for i in uq_sample_idx]
    logger.info(
        "Sampled %d UQMLP configs from grid of %d total",
        len(uq_configs), len(uq_full_grid),
    )

    # Phase 1: Tune.
    uq_tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(uq_configs, 1):
        logger.info("  UQMLP config %d/%d: %s", i, len(uq_configs), cfg)
        torch.manual_seed(_SEED)
        np.random.seed(_SEED)

        model_uq = UnconstrainedQuantileMLP(
            input_dim=uqmlp_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_uq = UnconstrainedQuantileTrainer(
            model=model_uq,
            device=device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            ordering_penalty_weight=cfg["ordering_penalty_weight"],
            lr=cfg["lr"],
            max_epochs=_UQMLP_MAX_EPOCHS,
            patience=_UQMLP_PATIENCE,
        )
        result_uq = trainer_uq.train_with_early_stopping(
            X_train_uq, y_train_diff, X_val_uq, y_val_diff,
        )
        val_eval_uq = trainer_uq.evaluate(X_val_uq, y_val_diff, y_val_wins)
        val_brier_uq = val_eval_uq["brier"]
        best_epoch_uq = result_uq["best_epoch"]
        logger.info(
            "    → val_brier=%.4f  best_epoch=%d", val_brier_uq, best_epoch_uq,
        )
        uq_tune_results.append((cfg, val_brier_uq, best_epoch_uq))

    selected_uq, median_epoch_uq = _uqmlp_select_best_config(
        uq_tune_results, top_k=5,
    )
    logger.info("UQMLP selected config: %s", selected_uq)
    logger.info("UQMLP median best_epoch: %d", median_epoch_uq)

    # Phase 2: Retrain on augmented train+val.
    preproc_final_uq = FeaturePreprocessor()
    X_trainval_uq = preproc_final_uq.fit_transform(X_trainval_raw_fn)
    uqmlp_input_dim_final = preproc_final_uq.effective_input_dim

    n_retrain_uq = _compute_retrain_epochs(
        median_epoch_uq, len(train_aug), len(trainval_aug),
    )
    logger.info(
        "UQMLP retrain: %d epochs (scaled from %d)", n_retrain_uq, median_epoch_uq,
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    model_uq_final = UnconstrainedQuantileMLP(
        input_dim=uqmlp_input_dim_final,
        hidden_dims=selected_uq["hidden_dims"],
        dropout=selected_uq["dropout"],
    )
    trainer_uq_final = UnconstrainedQuantileTrainer(
        model=model_uq_final,
        device=device,
        l1_lambda=selected_uq["l1_lambda"],
        l2_lambda=selected_uq["l2_lambda"],
        ordering_penalty_weight=selected_uq["ordering_penalty_weight"],
        lr=selected_uq["lr"],
        max_epochs=n_retrain_uq,
    )
    trainer_uq_final.retrain(X_trainval_uq, y_trainval_diff_fn, n_retrain_uq)

    uqmlp_wrapper = _QuantileMLPWrapper(trainer_uq_final)

    # Phase 3: Evaluate.
    X_trainval_eval_uq = preproc_final_uq.transform(X_trainval_eval_raw)
    X_h24_uq = preproc_final_uq.transform(X_h24_raw)
    X_h25_uq = preproc_final_uq.transform(X_h25_raw)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_uq, y_trainval_wins_eval),
        ("holdout_2024", X_h24_uq, y_h24),
        ("holdout_2025", X_h25_uq, y_h25),
    ]:
        preds = uqmlp_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": uqmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            uqmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging on holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _mlp_aug_avg_preds(
            uqmlp_wrapper, holdout_df, feature_cols, preproc_final_uq,
        )
        uqmlp_aug_avg[split_name] = avg_preds
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": uqmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            uqmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    uqmlp_elapsed = time.time() - uqmlp_t0
    logger.info(
        "Unconstrained Quantile MLP complete (%.1fs / %.1f min)",
        uqmlp_elapsed, uqmlp_elapsed / 60,
    )

    # ==================================================================
    # 5. MLP FUZZY CLASSIFIER
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: fuzzy_classifier_m1 (%d configs, top-5 median)",
        args.n_fuzzy_configs,
    )
    logger.info("=" * 60)

    fuzzy_t0 = time.time()
    fuzzy_model_name = "fuzzy_classifier_m2"

    # Fit fresh preprocessor for tuning.
    preproc_tune_fz = FeaturePreprocessor()
    X_train_fz = preproc_tune_fz.fit_transform(X_train_raw)
    X_val_fz = preproc_tune_fz.transform(X_val_raw)
    fuzzy_input_dim = preproc_tune_fz.effective_input_dim

    # Sample configs.
    rng_fz = np.random.RandomState(_SEED + 2)
    fz_keys = list(_FUZZY_PARAM_GRID.keys())
    fz_values = list(_FUZZY_PARAM_GRID.values())
    fz_full_grid = list(itertools.product(*fz_values))
    fz_sample_idx = rng_fz.choice(
        len(fz_full_grid),
        size=min(args.n_fuzzy_configs, len(fz_full_grid)),
        replace=False,
    )
    fz_configs = [dict(zip(fz_keys, fz_full_grid[i])) for i in fz_sample_idx]
    logger.info(
        "Sampled %d Fuzzy configs from grid of %d total",
        len(fz_configs), len(fz_full_grid),
    )

    # Phase 1: Tune.
    fz_tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(fz_configs, 1):
        logger.info("  Fuzzy config %d/%d: %s", i, len(fz_configs), cfg)
        torch.manual_seed(_SEED)
        np.random.seed(_SEED)

        model_fz = FuzzyClassifierMLP(
            input_dim=fuzzy_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_fz = FuzzyClassifierTrainer(
            model=model_fz,
            device=device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            penalty_weight=cfg["penalty_weight"],
            max_epochs=_FUZZY_MAX_EPOCHS,
            patience=_FUZZY_PATIENCE,
        )
        result_fz = trainer_fz.train_with_early_stopping(
            X_train_fz, y_train_wins, X_val_fz, y_val_wins,
        )
        # Evaluate using method 1 for Brier score.
        fz_wrapper_tune = _FuzzyClassifierWrapper(trainer_fz, method=2)
        val_preds_fz = fz_wrapper_tune.predict_proba(X_val_fz)
        val_brier_fz = float(np.mean((val_preds_fz - y_val_wins) ** 2))
        best_epoch_fz = result_fz["best_epoch"]
        logger.info(
            "    → val_brier=%.4f  best_epoch=%d", val_brier_fz, best_epoch_fz,
        )
        fz_tune_results.append((cfg, val_brier_fz, best_epoch_fz))

    selected_fz, median_epoch_fz = _fuzzy_select_best_config(
        fz_tune_results, top_k=5,
    )
    logger.info("Fuzzy selected config: %s", selected_fz)
    logger.info("Fuzzy median best_epoch: %d", median_epoch_fz)

    # Phase 2: Retrain on augmented train+val.
    X_trainval_raw_fz, _, y_trainval_wins_fz = _mlp_extract(trainval_aug, feature_cols)
    preproc_final_fz = FeaturePreprocessor()
    X_trainval_fz = preproc_final_fz.fit_transform(X_trainval_raw_fz)
    fuzzy_input_dim_final = preproc_final_fz.effective_input_dim

    n_retrain_fz = _compute_retrain_epochs(
        median_epoch_fz, len(train_aug), len(trainval_aug),
    )
    logger.info(
        "Fuzzy retrain: %d epochs (scaled from %d)", n_retrain_fz, median_epoch_fz,
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    model_fz_final = FuzzyClassifierMLP(
        input_dim=fuzzy_input_dim_final,
        hidden_dims=selected_fz["hidden_dims"],
        dropout=selected_fz["dropout"],
    )
    trainer_fz_final = FuzzyClassifierTrainer(
        model=model_fz_final,
        device=device,
        l1_lambda=selected_fz["l1_lambda"],
        l2_lambda=selected_fz["l2_lambda"],
        lr=selected_fz["lr"],
        penalty_weight=selected_fz["penalty_weight"],
        max_epochs=n_retrain_fz,
    )
    trainer_fz_final.retrain(X_trainval_fz, y_trainval_wins_fz, n_retrain_fz)

    fuzzy_wrapper = _FuzzyClassifierWrapper(trainer_fz_final, method=2)

    # Phase 3: Evaluate.
    X_trainval_eval_fz = preproc_final_fz.transform(X_trainval_eval_raw)
    X_h24_fz = preproc_final_fz.transform(X_h24_raw)
    X_h25_fz = preproc_final_fz.transform(X_h25_raw)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_fz, y_trainval_wins_eval),
        ("holdout_2024", X_h24_fz, y_h24),
        ("holdout_2025", X_h25_fz, y_h25),
    ]:
        preds = fuzzy_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": fuzzy_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fuzzy_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging on holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _mlp_aug_avg_preds(
            fuzzy_wrapper, holdout_df, feature_cols, preproc_final_fz,
        )
        fuzzy_aug_avg[split_name] = avg_preds
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": fuzzy_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fuzzy_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    fuzzy_elapsed = time.time() - fuzzy_t0
    logger.info(
        "Fuzzy Classifier complete (%.1fs / %.1f min)",
        fuzzy_elapsed, fuzzy_elapsed / 60,
    )

    # ==================================================================
    # 6. EQUAL-WEIGHTED MLP ENSEMBLE
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Computing: mlp_ensemble (equal-weighted average of 3 MLPs)")
    logger.info("=" * 60)

    ensemble_model_name = "mlp_ensemble"

    for split_name, y_true in [
        ("holdout_2024_aug", y_h24),
        ("holdout_2025_aug", y_h25),
    ]:
        ensemble_preds = (
            fnmlp_aug_avg[split_name]
            + uqmlp_aug_avg[split_name]
            + fuzzy_aug_avg[split_name]
        ) / 3.0
        metrics = _compute_metrics(ensemble_preds, y_true)
        results.append({"model": ensemble_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            ensemble_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # ==================================================================
    # 7. Write results
    # ==================================================================
    results_path = _OUTPUT_DIR / "mlp_trio_results.txt"
    _write_results(results, results_path)

    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("All results saved to %s", results_path)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("MLP trio holdout evaluation failed!")
        sys.exit(1)
