"""Holdout evaluation for all Stage 2 models.

Trains benchmark models (RF, LightGBM, LogReg), XGBoost, custom GBT,
split-normal GBT, Franken-Normal MLP, Franken-Normal GBT, Unconstrained
Quantile MLP, MLP Fuzzy Classifier, and an equal-weighted MLP ensemble
on a 70/30 season-level train/val split (excluding 2020, 2024, 2025),
then evaluates on 2024 and 2025 holdout data.

All models train on augmented (A/B swapped) data; all evaluation uses
non-augmented data.  Additionally computes "augmented averaging"
predictions (average of canonical and flipped-swapped predictions) as
a denoising check.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_holdout_evaluation.py [--n-workers 4] \
    [--n-xgb-configs 250] [--n-gbt-configs 160] [--n-sngbt-configs 150] \
    [--n-fnmlp-configs 30] [--n-fngbt-configs 150] \
    [--n-uqmlp-configs 30] [--n-fuzzy-configs 30]

Outputs:
    src/stage_2_models/out_of_sample_performance/results.txt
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
from sklearn.model_selection import ParameterSampler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

from src.stage_2_models.benchmark_models import (  # noqa: E402
    LightGBMBenchmark,
    LogisticRegressionBenchmark,
    RandomForestBenchmark,
    ResidualBoostedModel,
    XGBoostBenchmark,
    _INCREASED_FEATURE_SET_COLS,
    _LOGREG_FULL_PARAM_GRID,
    _METADATA_COLS,
    _REDUCED_LR_FEATURE_COLS,
    _REDUCED_LR_PARAM_GRID,
    _REDUCED_RF_FEATURE_COLS,
    _REDUCED_RF_PARAM_GRID,
    _RF_PARAM_GRID,
    _SIMPLEST_LR_FEATURE_COLS,
    _SIMPLEST_LR_PARAM_GRID,
    _SIMPLEST_RF_FEATURE_COLS,
    _SIMPLEST_RF_PARAM_GRID,
    _XGB_PARAM_DISTRIBUTIONS,
)
from src.stage_2_models.custom_tree_ensemble.model import (  # noqa: E402
    GradientBoostedTreeEnsemble,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)
from scripts.train_stage2_custom_gbt import (  # noqa: E402
    _add_point_diff,
    _GBTAnalyticsWrapper,
    _GBTEnsembleWrapper,
    _PARAM_GRID as _GBT_PARAM_GRID,
    _prepare_arrays,
    _select_median_config,
    _tune_in_subprocess as _gbt_tune_in_subprocess,
    _TUNING_PATIENCE as _GBT_TUNING_PATIENCE,
)
from src.stage_2_models.split_normal_gbt.model import (  # noqa: E402
    SplitNormalGBTEnsemble,
)
from scripts.train_stage2_split_normal_gbt import (  # noqa: E402
    _PARAM_GRID as _SNGBT_PARAM_GRID,
    _prepare_arrays as _sngbt_prepare_arrays,
    _select_median_config as _sngbt_select_median_config,
    _SplitNormalGBTWrapper,
    _tune_in_subprocess as _sngbt_tune_in_subprocess,
    _TUNING_PATIENCE as _SNGBT_TUNING_PATIENCE,
)
import torch  # noqa: E402
from src.stage_2_models.franken_normal_mlp.model import FrankenNormalMLP  # noqa: E402
from src.stage_2_models.franken_normal_mlp.training import (  # noqa: E402
    FeaturePreprocessor as FNMLPPreprocessor,
    FrankenNormalTrainer,
)
from scripts.train_stage2_franken_normal_mlp import (  # noqa: E402
    _PARAM_GRID as _FNMLP_PARAM_GRID,
    _TUNING_MAX_EPOCHS as _FNMLP_MAX_EPOCHS,
    _TUNING_PATIENCE as _FNMLP_PATIENCE,
    _FrankenMLPWrapper,
    _select_best_config as _fnmlp_select_best_config,
)
from src.stage_2_models.franken_normal_gbt.model import (  # noqa: E402
    FrankenNormalQuantileGBT,
)
from scripts.train_stage2_franken_normal_gbt import (  # noqa: E402
    _PARAM_GRID as _FNGBT_PARAM_GRID,
    _FrankenNormalQuantileGBTWrapper as _FrankenGBTWrapper,
    _prepare_arrays as _fngbt_prepare_arrays,
    _select_median_config as _fngbt_select_median_config,
    _tune_in_subprocess as _fngbt_tune_in_subprocess,
    _TUNING_PATIENCE as _FNGBT_TUNING_PATIENCE,
)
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
from src.stage_2_models.mlp_fuzzy_classifier.model import (  # noqa: E402
    FuzzyClassifierMLP,
)
from src.stage_2_models.mlp_fuzzy_classifier.training import (  # noqa: E402
    FuzzyClassifierTrainer,
)
from scripts.train_stage2_mlp_fuzzy_classifier import (  # noqa: E402
    _PARAM_GRID as _FUZZY_PARAM_GRID,
    _FuzzyClassifierWrapper,
    _select_best_config as _fuzzy_select_best_config,
    _TUNING_MAX_EPOCHS as _FUZZY_MAX_EPOCHS,
    _TUNING_PATIENCE as _FUZZY_PATIENCE,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_DIR = Path("src/stage_2_models/out_of_sample_performance")

# NaN fill map for RF with increased feature set.
# tree_pred_point_diff (~44% NaN), diff_pom_rank (~66% NaN),
# diff_conf_close_game_win_rate (~4% NaN) all get neutral fill values.
_INCREASED_NAN_FILL: dict[str, float] = {
    "diff_conf_close_game_win_rate": 0.0,
    "tree_pred_point_diff": 0.0,
    "diff_pom_rank": 0.0,
}

# XGBoost integer hyperparameters for median rounding.
_XGB_INT_HP: set[str] = {"max_depth", "min_child_weight", "n_estimators"}


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------


def _split_holdout_data(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train, val, holdout_2024, holdout_2025.

    Parameters
    ----------
    df : DataFrame
        Full Stage 2 dataset.
    random_state : int
        Seed for shuffling seasons.

    Returns
    -------
    train, val, holdout_2024, holdout_2025 : DataFrames
    """
    holdout_2024 = df[df["Season"] == 2024].copy().reset_index(drop=True)
    holdout_2025 = df[df["Season"] == 2025].copy().reset_index(drop=True)

    remaining = df[
        (df["Season"] != 2020)
        & (df["Season"] != 2024)
        & (df["Season"] != 2025)
    ].copy()

    seasons = np.array(sorted(remaining["Season"].unique()))
    rng = np.random.default_rng(random_state)
    rng.shuffle(seasons)

    n_train = int(len(seasons) * 0.70)
    train_seasons = set(seasons[:n_train].tolist())
    val_seasons = set(seasons[n_train:].tolist())

    train = remaining[remaining["Season"].isin(train_seasons)].copy().reset_index(drop=True)
    val = remaining[remaining["Season"].isin(val_seasons)].copy().reset_index(drop=True)

    logger.info(
        "Data split — Train: %d rows (%d seasons: %s) | "
        "Val: %d rows (%d seasons: %s) | "
        "Holdout 2024: %d rows | Holdout 2025: %d rows",
        len(train), len(train_seasons), sorted(train_seasons),
        len(val), len(val_seasons), sorted(val_seasons),
        len(holdout_2024), len(holdout_2025),
    )
    return train, val, holdout_2024, holdout_2025


# ---------------------------------------------------------------------------
# Augmentation utilities
# ---------------------------------------------------------------------------


def _augment_with_swap(df: pd.DataFrame) -> pd.DataFrame:
    """Augment by appending A/B-swapped copies (2x rows)."""
    swapped = _build_swapped_df(df)
    return pd.concat([df, swapped], ignore_index=True)


def _augment_with_swap_gbt(df: pd.DataFrame) -> pd.DataFrame:
    """Augment with A/B swap, also negating point_diff for GBT targets."""
    swapped = _build_swapped_df(df)
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()
    return pd.concat([df, swapped], ignore_index=True)


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------


def _compute_metrics(
    preds: np.ndarray, y_true: np.ndarray,
) -> dict[str, float]:
    """Compute Brier score, log loss, and accuracy from predictions."""
    brier = float(np.mean((preds - y_true) ** 2))
    clipped = np.clip(preds, 1e-15, 1.0 - 1e-15)
    log_loss = -float(np.mean(
        y_true * np.log(clipped) + (1.0 - y_true) * np.log(1.0 - clipped)
    ))
    accuracy = float(np.mean((preds > 0.5).astype(int) == y_true))
    return {"brier": brier, "log_loss": log_loss, "accuracy": accuracy}


def _augmented_avg_predictions(
    model: object,
    holdout_df: pd.DataFrame,
    prepare_fn: callable,
) -> np.ndarray:
    """Compute denoised predictions by averaging canonical + flipped-swapped.

    Parameters
    ----------
    model : object
        Must have a ``predict_proba(X) -> 1D array`` method.
    holdout_df : DataFrame
        Non-augmented holdout data.
    prepare_fn : callable
        Function that takes a DataFrame and returns the feature matrix
        (ndarray or DataFrame) suitable for ``model.predict_proba``.

    Returns
    -------
    averaged : ndarray
        Denoised predictions for the N original games.
    """
    aug_df = _augment_with_swap(holdout_df)
    N = len(holdout_df)
    X_aug = prepare_fn(aug_df)
    preds_all = model.predict_proba(X_aug)
    canonical_preds = preds_all[:N]
    swapped_preds = 1.0 - preds_all[N:]
    return 0.5 * canonical_preds + 0.5 * swapped_preds


def _augmented_avg_predictions_gbt(
    wrapper: object,
    holdout_df: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Compute denoised predictions for GBT (needs point_diff negation)."""
    aug_df = _augment_with_swap_gbt(holdout_df)
    N = len(holdout_df)
    cols = [c for c in feature_cols if c in aug_df.columns]
    X_aug = aug_df[cols].to_numpy(dtype=np.float64)
    preds_all = wrapper.predict_proba(X_aug)
    canonical_preds = preds_all[:N]
    swapped_preds = 1.0 - preds_all[N:]
    return 0.5 * canonical_preds + 0.5 * swapped_preds


# ---------------------------------------------------------------------------
# Benchmark model evaluation helper
# ---------------------------------------------------------------------------


def _evaluate_benchmark_model(
    model: object,
    model_name: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    trainval: pd.DataFrame,
    holdout_2024: pd.DataFrame,
    holdout_2025: pd.DataFrame,
    results: list[dict],
    *,
    restrict_cols: list[str] | None = None,
) -> None:
    """Tune, retrain, and evaluate a benchmark model.

    Parameters
    ----------
    model : benchmark model instance
        Must have get_feature_cols, prepare_X, tune, fit, predict_proba,
        brier_score, log_loss, accuracy_rate methods.
    model_name : str
        Label for results output.
    train, val, trainval, holdout_2024, holdout_2025 : DataFrames
    results : list[dict]
        Accumulator for result rows.
    restrict_cols : list[str] | None
        If provided, filter DataFrames to only these feature columns
        plus metadata before calling get_feature_cols.  Needed for
        LightGBM increased variant.
    """
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Training: %s", model_name)
    logger.info("=" * 60)

    # Optionally restrict columns (for LightGBM increased).
    if restrict_cols is not None:
        keep = set(restrict_cols) | set(_METADATA_COLS) | {"target_a_wins"}
        train = train[[c for c in train.columns if c in keep]].copy()
        val = val[[c for c in val.columns if c in keep]].copy()
        trainval = trainval[[c for c in trainval.columns if c in keep]].copy()
        holdout_2024 = holdout_2024[[c for c in holdout_2024.columns if c in keep]].copy()
        holdout_2025 = holdout_2025[[c for c in holdout_2025.columns if c in keep]].copy()

    # Set feature columns.
    model.get_feature_cols(train)

    # Fit imputer for models that need it (LogReg, ResidualBoosted).
    if hasattr(model, "fit_imputer"):
        model.fit_imputer(trainval)

    # Augment training data.
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)

    X_train_aug = model.prepare_X(train_aug)
    X_val = model.prepare_X(val)
    y_train_aug = train_aug["target_a_wins"].to_numpy()
    y_val = val["target_a_wins"].to_numpy()

    # Phase 1: Tune hyperparameters.
    logger.info("Tuning %s on augmented train → non-augmented val...", model_name)
    best_params = model.tune(X_train_aug, y_train_aug, X_val, y_val)
    logger.info("%s best params: %s", model_name, best_params)

    # Phase 2: Retrain on augmented train+val.
    logger.info("Retraining %s on augmented train+val...", model_name)
    X_trainval_aug = model.prepare_X(trainval_aug)
    y_trainval_aug = trainval_aug["target_a_wins"].to_numpy()
    model.fit(X_trainval_aug, y_trainval_aug, params=best_params)

    # Phase 3: Evaluate on non-augmented data.
    X_trainval = model.prepare_X(trainval)
    y_trainval = trainval["target_a_wins"].to_numpy()
    X_h24 = model.prepare_X(holdout_2024)
    y_h24 = holdout_2024["target_a_wins"].to_numpy()
    X_h25 = model.prepare_X(holdout_2025)
    y_h25 = holdout_2025["target_a_wins"].to_numpy()

    for split_name, X, y in [
        ("in_sample", X_trainval, y_trainval),
        ("holdout_2024", X_h24, y_h24),
        ("holdout_2025", X_h25, y_h25),
    ]:
        metrics = _compute_metrics(model.predict_proba(X), y)
        results.append({"model": model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Phase 4: Augmented averaging on holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _augmented_avg_predictions(model, holdout_df, model.prepare_X)
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    elapsed = time.time() - t0
    logger.info("%s complete (%.1fs)", model_name, elapsed)


# ---------------------------------------------------------------------------
# Results output
# ---------------------------------------------------------------------------


def _write_results(results: list[dict], output_path: Path) -> None:
    """Write formatted results table to a text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "HOLDOUT EVALUATION RESULTS",
        "=" * 90,
        "",
        f"{'Model':<35}{'Split':<20}{'Brier':>10}{'Log Loss':>12}{'Accuracy':>10}",
        "-" * 87,
    ]

    for r in results:
        lines.append(
            f"{r['model']:<35}{r['split']:<20}"
            f"{r['brier']:>10.6f}{r['log_loss']:>12.6f}{r['accuracy']:>10.4f}"
        )

    output_path.write_text("\n".join(lines) + "\n")
    logger.info("Results written to %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Holdout evaluation for all Stage 2 models."
    )
    parser.add_argument(
        "--n-workers", type=int, default=4,
        help="Parallel workers for XGBoost and GBT tuning (default: 4).",
    )
    parser.add_argument(
        "--n-xgb-configs", type=int, default=250,
        help="Number of XGBoost hyperparameter configs (default: 250).",
    )
    parser.add_argument(
        "--n-gbt-configs", type=int, default=160,
        help="Number of custom GBT hyperparameter configs (default: 160).",
    )
    parser.add_argument(
        "--n-sngbt-configs", type=int, default=150,
        help="Number of split-normal GBT hyperparameter configs (default: 150).",
    )
    parser.add_argument(
        "--n-fnmlp-configs", type=int, default=30,
        help="Number of Franken-Normal MLP hyperparameter configs (default: 30).",
    )
    parser.add_argument(
        "--n-fngbt-configs", type=int, default=150,
        help="Number of Franken-Normal GBT hyperparameter configs (default: 150).",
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

    logger.info(
        "Settings: n_workers=%d, n_xgb_configs=%d, n_gbt_configs=%d, "
        "n_sngbt_configs=%d, n_fnmlp_configs=%d, n_fngbt_configs=%d, "
        "n_uqmlp_configs=%d, n_fuzzy_configs=%d",
        args.n_workers, args.n_xgb_configs, args.n_gbt_configs,
        args.n_sngbt_configs, args.n_fnmlp_configs, args.n_fngbt_configs,
        args.n_uqmlp_configs, args.n_fuzzy_configs,
    )

    # ------------------------------------------------------------------
    # 1. Load dataset and add point_diff (needed for GBT)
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

    results: list[dict] = []

    # ==================================================================
    # 3. BENCHMARK MODELS
    # ==================================================================

    benchmark_configs: list[tuple[str, object, dict]] = [
        # RF reduced
        (
            "rf_reduced",
            RandomForestBenchmark(
                feature_cols=_REDUCED_RF_FEATURE_COLS,
                nan_fill={},
                param_grid=_REDUCED_RF_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # RF simplest
        (
            "rf_simplest",
            RandomForestBenchmark(
                feature_cols=_SIMPLEST_RF_FEATURE_COLS,
                nan_fill={},
                param_grid=_SIMPLEST_RF_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # RF increased
        (
            "rf_increased",
            RandomForestBenchmark(
                feature_cols=list(_INCREASED_FEATURE_SET_COLS),
                nan_fill=_INCREASED_NAN_FILL,
                param_grid=_RF_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # LightGBM increased (restrict columns so get_feature_cols picks
        # up only the increased feature set)
        (
            "lgbm_increased",
            LightGBMBenchmark(random_state=42),
            {"restrict_cols": list(_INCREASED_FEATURE_SET_COLS)},
        ),
        # LogReg reduced
        (
            "logreg_reduced",
            LogisticRegressionBenchmark(
                feature_cols=_REDUCED_LR_FEATURE_COLS,
                nan_strategy="fill_map",
                param_grid=_REDUCED_LR_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # LogReg simplest
        (
            "logreg_simplest",
            LogisticRegressionBenchmark(
                feature_cols=_SIMPLEST_LR_FEATURE_COLS,
                nan_strategy="fill_map",
                param_grid=_SIMPLEST_LR_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # LogReg increased
        (
            "logreg_increased",
            LogisticRegressionBenchmark(
                feature_cols=list(_INCREASED_FEATURE_SET_COLS),
                nan_strategy="median",
                param_grid=_LOGREG_FULL_PARAM_GRID,
                random_state=42,
            ),
            {},
        ),
        # Residual Boosted (LR + RF)
        (
            "residual_boosted",
            ResidualBoostedModel(random_state=42, n_search_iter=40),
            {},
        ),
    ]

    for model_name, model, kwargs in benchmark_configs:
        _evaluate_benchmark_model(
            model, model_name,
            train, val, trainval, holdout_2024, holdout_2025,
            results, **kwargs,
        )

    benchmark_elapsed = time.time() - start
    logger.info(
        "All benchmarks complete (%.1fs / %.1f min)",
        benchmark_elapsed, benchmark_elapsed / 60,
    )

    # ==================================================================
    # 4. XGBOOST (250 configs, top-15 → median)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: xgboost (250 configs, top-15 median)")
    logger.info("=" * 60)

    xgb_t0 = time.time()

    xgb_model = XGBoostBenchmark(
        random_state=42,
        n_search_iter=args.n_xgb_configs,
        n_tune_workers=args.n_workers,
    )
    xgb_model.get_feature_cols(train)

    # Augment training data.
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)

    X_train_aug_xgb = xgb_model.prepare_X(train_aug)
    X_val_xgb = xgb_model.prepare_X(val)
    y_train_aug = train_aug["target_a_wins"].to_numpy()
    y_val = val["target_a_wins"].to_numpy()

    # Generate sampler and run tuning to get raw results.
    sampler = list(ParameterSampler(
        _XGB_PARAM_DISTRIBUTIONS,
        n_iter=args.n_xgb_configs,
        random_state=42,
    ))

    logger.info(
        "XGB tuning: %d configs, %d workers",
        len(sampler), args.n_workers,
    )

    if args.n_workers > 1:
        raw_results = xgb_model._tune_in_subprocess(
            sampler, X_train_aug_xgb, y_train_aug,
            X_val_xgb, y_val, args.n_workers,
        )
    else:
        raw_results = xgb_model._tune_sequential(
            sampler, X_train_aug_xgb, y_train_aug,
            X_val_xgb, y_val,
        )

    # Compute top-15 median hyperparameters.
    top_k = min(15, len(raw_results))
    sorted_results = sorted(raw_results, key=lambda r: r[1])
    top_results = sorted_results[:top_k]

    logger.info(
        "XGB top-%d Brier range: [%.4f, %.4f]",
        top_k, top_results[0][1], top_results[-1][1],
    )
    for i, (cfg, brier, n_est) in enumerate(top_results, 1):
        logger.info("  #%d: Brier=%.4f n_est=%d %s", i, brier, n_est, cfg)

    xgb_median_params: dict = {}
    for hp in top_results[0][0].keys():
        values = [r[0][hp] for r in top_results]
        med = float(np.median(values))
        xgb_median_params[hp] = int(round(med)) if hp in _XGB_INT_HP else med

    n_est_values = [r[2] for r in top_results]
    xgb_median_params["n_estimators"] = int(round(float(np.median(n_est_values))))

    logger.info("XGB median-of-top-%d params: %s", top_k, xgb_median_params)

    # Retrain on augmented train+val with fixed params (no early stopping).
    xgb_final = XGBoostBenchmark(random_state=42)
    xgb_final.get_feature_cols(trainval)

    X_trainval_aug_xgb = xgb_final.prepare_X(trainval_aug)
    y_trainval_aug = trainval_aug["target_a_wins"].to_numpy()

    xgb_final.fit(X_trainval_aug_xgb, y_trainval_aug, params=xgb_median_params)

    # Evaluate.
    X_trainval_xgb = xgb_final.prepare_X(trainval)
    y_trainval = trainval["target_a_wins"].to_numpy()
    X_h24_xgb = xgb_final.prepare_X(holdout_2024)
    y_h24 = holdout_2024["target_a_wins"].to_numpy()
    X_h25_xgb = xgb_final.prepare_X(holdout_2025)
    y_h25 = holdout_2025["target_a_wins"].to_numpy()

    for split_name, X, y in [
        ("in_sample", X_trainval_xgb, y_trainval),
        ("holdout_2024", X_h24_xgb, y_h24),
        ("holdout_2025", X_h25_xgb, y_h25),
    ]:
        metrics = _compute_metrics(xgb_final.predict_proba(X), y)
        results.append({"model": "xgboost", "split": split_name, **metrics})
        logger.info(
            "xgboost %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            split_name, metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _augmented_avg_predictions(
            xgb_final, holdout_df, xgb_final.prepare_X,
        )
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": "xgboost", "split": split_name, **metrics})
        logger.info(
            "xgboost %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            split_name, metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    xgb_elapsed = time.time() - xgb_t0
    logger.info("XGBoost complete (%.1fs / %.1f min)", xgb_elapsed, xgb_elapsed / 60)

    # ==================================================================
    # 5. CUSTOM GRADIENT BOOSTED TREE ENSEMBLE (160 configs, top-10 median)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: custom_gbt (160 configs, top-10 median)")
    logger.info("=" * 60)

    gbt_t0 = time.time()

    gbt_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("GBT using %d feature columns", len(gbt_feature_cols))

    # Augment with GBT-specific swap (negates point_diff).
    train_aug_gbt = _augment_with_swap_gbt(train)
    trainval_aug_gbt = _augment_with_swap_gbt(trainval)

    X_train_gbt, y_train_diff_gbt, y_train_wins_gbt = _prepare_arrays(
        train_aug_gbt, gbt_feature_cols,
    )
    X_val_gbt, y_val_diff_gbt, y_val_wins_gbt = _prepare_arrays(
        val, gbt_feature_cols,
    )

    # Sample random configs.
    rng = np.random.RandomState(42)
    all_keys = list(_GBT_PARAM_GRID.keys())
    all_values = list(_GBT_PARAM_GRID.values())
    full_grid = list(itertools.product(*all_values))
    sample_idx = rng.choice(
        len(full_grid),
        size=min(args.n_gbt_configs, len(full_grid)),
        replace=False,
    )
    gbt_configs = [dict(zip(all_keys, full_grid[i])) for i in sample_idx]
    logger.info(
        "Sampled %d GBT configs from grid of %d total",
        len(gbt_configs), len(full_grid),
    )

    # Run parallel tuning in subprocess.
    gbt_results = _gbt_tune_in_subprocess(
        gbt_configs,
        X_train_gbt, y_train_diff_gbt, y_train_wins_gbt,
        X_val_gbt, y_val_diff_gbt, y_val_wins_gbt,
        n_original_rows=len(train),
        tuning_patience=_GBT_TUNING_PATIENCE,
        n_workers=args.n_workers,
    )

    # Select median config from top-10.
    gbt_median_config = _select_median_config(gbt_results, top_k=10)
    gbt_median_n_estimators = gbt_median_config.pop("n_estimators")

    logger.info("GBT median config: %s", gbt_median_config)
    logger.info("GBT median n_estimators: %d", gbt_median_n_estimators)

    # Retrain on augmented train+val with fixed n_estimators.
    X_trainval_gbt, y_trainval_diff_gbt, y_trainval_wins_gbt = _prepare_arrays(
        trainval_aug_gbt, gbt_feature_cols,
    )

    retrain_config = dict(gbt_median_config)
    retrain_config["n_estimators"] = gbt_median_n_estimators

    model_gbt = GradientBoostedTreeEnsemble(
        **retrain_config,
        random_state=42,
        patience=gbt_median_n_estimators,  # effectively no early stopping
    )
    model_gbt.fit(
        X_trainval_gbt, y_trainval_diff_gbt, y_trainval_wins_gbt,
        n_original_rows=len(trainval),
    )

    # Evaluate using three probability variants.
    X_trainval_eval_gbt, _, y_trainval_wins_eval = _prepare_arrays(
        trainval, gbt_feature_cols,
    )
    X_h24_gbt, _, y_h24_wins_gbt = _prepare_arrays(holdout_2024, gbt_feature_cols)
    X_h25_gbt, _, y_h25_wins_gbt = _prepare_arrays(holdout_2025, gbt_feature_cols)

    gbt_wrappers: list[tuple[str, object]] = [
        ("custom_gbt_normal_cdf", _GBTAnalyticsWrapper(model_gbt, prob_col=2)),
        ("custom_gbt_logit_sigmoid", _GBTAnalyticsWrapper(model_gbt, prob_col=3)),
        ("custom_gbt_ensemble", _GBTEnsembleWrapper(model_gbt)),
    ]

    for wrapper_name, wrapper in gbt_wrappers:
        for split_name, X, y in [
            ("in_sample", X_trainval_eval_gbt, y_trainval_wins_eval),
            ("holdout_2024", X_h24_gbt, y_h24_wins_gbt),
            ("holdout_2025", X_h25_gbt, y_h25_wins_gbt),
        ]:
            metrics = _compute_metrics(wrapper.predict_proba(X), y)
            results.append({"model": wrapper_name, "split": split_name, **metrics})
            logger.info(
                "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
                wrapper_name, split_name,
                metrics["brier"], metrics["log_loss"], metrics["accuracy"],
            )

        # Augmented averaging for holdout sets.
        for split_name, holdout_df, y_true in [
            ("holdout_2024_aug", holdout_2024, y_h24_wins_gbt),
            ("holdout_2025_aug", holdout_2025, y_h25_wins_gbt),
        ]:
            avg_preds = _augmented_avg_predictions_gbt(
                wrapper, holdout_df, gbt_feature_cols,
            )
            metrics = _compute_metrics(avg_preds, y_true)
            results.append({"model": wrapper_name, "split": split_name, **metrics})
            logger.info(
                "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
                wrapper_name, split_name,
                metrics["brier"], metrics["log_loss"], metrics["accuracy"],
            )

    gbt_elapsed = time.time() - gbt_t0
    logger.info(
        "Custom GBT complete (%.1fs / %.1f min)",
        gbt_elapsed, gbt_elapsed / 60,
    )

    # ==================================================================
    # 6. SPLIT-NORMAL GRADIENT BOOSTED TREE ENSEMBLE
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: split_normal_gbt (%d configs, top-10 median)",
        args.n_sngbt_configs,
    )
    logger.info("=" * 60)

    sngbt_t0 = time.time()

    sngbt_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("Split-normal GBT using %d feature columns", len(sngbt_feature_cols))

    # Augment with GBT-specific swap (negates point_diff).
    train_aug_sngbt = _augment_with_swap_gbt(train)
    trainval_aug_sngbt = _augment_with_swap_gbt(trainval)

    X_train_sngbt, y_train_diff_sngbt, y_train_wins_sngbt = _sngbt_prepare_arrays(
        train_aug_sngbt, sngbt_feature_cols,
    )
    X_val_sngbt, y_val_diff_sngbt, y_val_wins_sngbt = _sngbt_prepare_arrays(
        val, sngbt_feature_cols,
    )

    # Sample random configs from the split-normal GBT grid.
    rng_sngbt = np.random.RandomState(43)  # different seed from custom GBT
    sngbt_all_keys = list(_SNGBT_PARAM_GRID.keys())
    sngbt_all_values = list(_SNGBT_PARAM_GRID.values())
    sngbt_full_grid = list(itertools.product(*sngbt_all_values))
    sngbt_sample_idx = rng_sngbt.choice(
        len(sngbt_full_grid),
        size=min(args.n_sngbt_configs, len(sngbt_full_grid)),
        replace=False,
    )
    sngbt_configs = [
        dict(zip(sngbt_all_keys, sngbt_full_grid[i])) for i in sngbt_sample_idx
    ]
    logger.info(
        "Sampled %d split-normal GBT configs from grid of %d total",
        len(sngbt_configs), len(sngbt_full_grid),
    )

    # Run parallel tuning in subprocess.
    sngbt_results = _sngbt_tune_in_subprocess(
        sngbt_configs,
        X_train_sngbt, y_train_diff_sngbt, y_train_wins_sngbt,
        X_val_sngbt, y_val_diff_sngbt, y_val_wins_sngbt,
        n_original_rows=len(train),
        tuning_patience=_SNGBT_TUNING_PATIENCE,
        n_workers=args.n_workers,
    )

    # Select median config from top-10.
    sngbt_median_config = _sngbt_select_median_config(sngbt_results, top_k=10)
    sngbt_median_n_estimators = sngbt_median_config.pop("n_estimators")

    logger.info("Split-normal GBT median config: %s", sngbt_median_config)
    logger.info("Split-normal GBT median n_estimators: %d", sngbt_median_n_estimators)

    # Retrain on augmented train+val with fixed n_estimators.
    X_trainval_sngbt, y_trainval_diff_sngbt, y_trainval_wins_sngbt = (
        _sngbt_prepare_arrays(trainval_aug_sngbt, sngbt_feature_cols)
    )

    sngbt_retrain_config = dict(sngbt_median_config)
    sngbt_retrain_config["n_estimators"] = sngbt_median_n_estimators

    model_sngbt = SplitNormalGBTEnsemble(
        **sngbt_retrain_config,
        random_state=42,
        patience=sngbt_median_n_estimators,  # effectively no early stopping
    )
    model_sngbt.fit(
        X_trainval_sngbt, y_trainval_diff_sngbt, y_trainval_wins_sngbt,
        n_original_rows=len(trainval),
    )

    # Evaluate using the single probability channel (split-normal CDF).
    X_trainval_eval_sngbt, _, y_trainval_wins_eval_sngbt = _sngbt_prepare_arrays(
        trainval, sngbt_feature_cols,
    )
    X_h24_sngbt, _, y_h24_wins_sngbt = _sngbt_prepare_arrays(
        holdout_2024, sngbt_feature_cols,
    )
    X_h25_sngbt, _, y_h25_wins_sngbt = _sngbt_prepare_arrays(
        holdout_2025, sngbt_feature_cols,
    )

    sngbt_wrapper = _SplitNormalGBTWrapper(model_sngbt)
    sngbt_model_name = "split_normal_gbt"

    for split_name, X, y in [
        ("in_sample", X_trainval_eval_sngbt, y_trainval_wins_eval_sngbt),
        ("holdout_2024", X_h24_sngbt, y_h24_wins_sngbt),
        ("holdout_2025", X_h25_sngbt, y_h25_wins_sngbt),
    ]:
        metrics = _compute_metrics(sngbt_wrapper.predict_proba(X), y)
        results.append({"model": sngbt_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            sngbt_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins_sngbt),
        ("holdout_2025_aug", holdout_2025, y_h25_wins_sngbt),
    ]:
        avg_preds = _augmented_avg_predictions_gbt(
            sngbt_wrapper, holdout_df, sngbt_feature_cols,
        )
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": sngbt_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            sngbt_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    sngbt_elapsed = time.time() - sngbt_t0
    logger.info(
        "Split-normal GBT complete (%.1fs / %.1f min)",
        sngbt_elapsed, sngbt_elapsed / 60,
    )

    # ==================================================================
    # 7. FRANKEN-NORMAL MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: franken_normal_mlp (%d configs, top-5 median)",
        args.n_fnmlp_configs,
    )
    logger.info("=" * 60)

    fnmlp_t0 = time.time()
    fnmlp_seed = 42
    fnmlp_device = torch.device("cpu")
    fnmlp_model_name = "franken_normal_mlp"

    fnmlp_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("Franken-Normal MLP using %d feature columns", len(fnmlp_feature_cols))

    # Augment train with GBT-style swap (negates point_diff).
    train_aug_fnmlp = _augment_with_swap_gbt(train)
    trainval_aug_fnmlp = _augment_with_swap_gbt(trainval)

    # Extract raw feature arrays.
    def _fnmlp_extract(df_: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = [c for c in fnmlp_feature_cols if c in df_.columns]
        X_ = df_[cols].to_numpy(dtype=np.float64)
        y_diff_ = df_["point_diff"].to_numpy(dtype=np.float64)
        y_wins_ = df_["target_a_wins"].to_numpy(dtype=np.float64)
        return X_, y_diff_, y_wins_

    X_train_raw_fnmlp, y_train_diff_fnmlp, y_train_wins_fnmlp = _fnmlp_extract(train_aug_fnmlp)
    X_val_raw_fnmlp, y_val_diff_fnmlp, y_val_wins_fnmlp = _fnmlp_extract(val)

    # Fit preprocessor on augmented train, transform val.
    preproc_tune = FNMLPPreprocessor()
    X_train_fnmlp = preproc_tune.fit_transform(X_train_raw_fnmlp)
    X_val_fnmlp = preproc_tune.transform(X_val_raw_fnmlp)
    fnmlp_input_dim = preproc_tune.effective_input_dim

    # Sequential hyperparameter tuning.
    rng_fnmlp = np.random.RandomState(fnmlp_seed)
    fnmlp_all_keys = list(_FNMLP_PARAM_GRID.keys())
    fnmlp_all_values = list(_FNMLP_PARAM_GRID.values())
    fnmlp_full_grid = list(itertools.product(*fnmlp_all_values))
    fnmlp_sample_idx = rng_fnmlp.choice(
        len(fnmlp_full_grid),
        size=min(args.n_fnmlp_configs, len(fnmlp_full_grid)),
        replace=False,
    )
    fnmlp_configs = [
        dict(zip(fnmlp_all_keys, fnmlp_full_grid[i])) for i in fnmlp_sample_idx
    ]
    logger.info(
        "Sampled %d Franken-Normal MLP configs from grid of %d total",
        len(fnmlp_configs), len(fnmlp_full_grid),
    )

    fnmlp_tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(fnmlp_configs, 1):
        logger.info("  FNMLP config %d/%d: %s", i, len(fnmlp_configs), cfg)
        torch.manual_seed(fnmlp_seed)
        np.random.seed(fnmlp_seed)

        model_fn = FrankenNormalMLP(
            input_dim=fnmlp_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_fn = FrankenNormalTrainer(
            model=model_fn,
            device=fnmlp_device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            max_epochs=_FNMLP_MAX_EPOCHS,
            patience=_FNMLP_PATIENCE,
        )
        result_fn = trainer_fn.train_with_early_stopping(
            X_train_fnmlp, y_train_diff_fnmlp,
            X_val_fnmlp, y_val_diff_fnmlp,
        )
        val_eval_fn = trainer_fn.evaluate(
            X_val_fnmlp, y_val_diff_fnmlp, y_val_wins_fnmlp,
        )
        val_brier_fn = val_eval_fn["brier"]
        best_epoch_fn = result_fn["best_epoch"]
        logger.info(
            "    → val_brier=%.4f  best_epoch=%d", val_brier_fn, best_epoch_fn,
        )
        fnmlp_tune_results.append((cfg, val_brier_fn, best_epoch_fn))

    selected_fnmlp, median_best_epoch_fnmlp = _fnmlp_select_best_config(
        fnmlp_tune_results, top_k=5,
    )
    logger.info("Franken-Normal MLP selected config: %s", selected_fnmlp)
    logger.info("Franken-Normal MLP median best_epoch: %d", median_best_epoch_fnmlp)

    # Retrain on augmented train+val with scaled epochs.
    X_trainval_raw_fnmlp, y_trainval_diff_fnmlp, _ = _fnmlp_extract(trainval_aug_fnmlp)

    preproc_final = FNMLPPreprocessor()
    X_trainval_fnmlp = preproc_final.fit_transform(X_trainval_raw_fnmlp)
    fnmlp_input_dim_final = preproc_final.effective_input_dim

    import math as _math
    n_retrain_epochs_fnmlp = max(1, int(_math.ceil(
        median_best_epoch_fnmlp * len(train_aug_fnmlp) / max(len(trainval_aug_fnmlp), 1)
    )))
    logger.info(
        "Franken-Normal MLP retrain: %d epochs (scaled from %d)",
        n_retrain_epochs_fnmlp, median_best_epoch_fnmlp,
    )

    torch.manual_seed(fnmlp_seed)
    np.random.seed(fnmlp_seed)
    model_fnmlp_final = FrankenNormalMLP(
        input_dim=fnmlp_input_dim_final,
        hidden_dims=selected_fnmlp["hidden_dims"],
        dropout=selected_fnmlp["dropout"],
    )
    trainer_fnmlp_final = FrankenNormalTrainer(
        model=model_fnmlp_final,
        device=fnmlp_device,
        l1_lambda=selected_fnmlp["l1_lambda"],
        l2_lambda=selected_fnmlp["l2_lambda"],
        lr=selected_fnmlp["lr"],
        max_epochs=n_retrain_epochs_fnmlp,
    )
    trainer_fnmlp_final.retrain(
        X_trainval_fnmlp, y_trainval_diff_fnmlp, n_retrain_epochs_fnmlp,
    )

    # Evaluate on non-augmented splits using the final preprocessor.
    fnmlp_wrapper = _FrankenMLPWrapper(trainer_fnmlp_final)

    X_trainval_eval_raw_fnmlp, _, y_trainval_wins_eval_fnmlp = _fnmlp_extract(trainval)
    X_trainval_eval_fnmlp = preproc_final.transform(X_trainval_eval_raw_fnmlp)

    X_h24_raw_fnmlp, _, y_h24_wins_fnmlp = _fnmlp_extract(holdout_2024)
    X_h24_fnmlp = preproc_final.transform(X_h24_raw_fnmlp)

    X_h25_raw_fnmlp, _, y_h25_wins_fnmlp = _fnmlp_extract(holdout_2025)
    X_h25_fnmlp = preproc_final.transform(X_h25_raw_fnmlp)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_fnmlp, y_trainval_wins_eval_fnmlp),
        ("holdout_2024", X_h24_fnmlp, y_h24_wins_fnmlp),
        ("holdout_2025", X_h25_fnmlp, y_h25_wins_fnmlp),
    ]:
        preds = fnmlp_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": fnmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fnmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    fnmlp_aug_avg_preds: dict[str, np.ndarray] = {}
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins_fnmlp),
        ("holdout_2025_aug", holdout_2025, y_h25_wins_fnmlp),
    ]:
        aug_df = _augment_with_swap_gbt(holdout_df)
        N_orig = len(holdout_df)
        X_aug_raw, _, _ = _fnmlp_extract(aug_df)
        X_aug_pp = preproc_final.transform(X_aug_raw)
        preds_all = fnmlp_wrapper.predict_proba(X_aug_pp)
        canonical_preds = preds_all[:N_orig]
        swapped_preds = 1.0 - preds_all[N_orig:]
        avg_preds = 0.5 * canonical_preds + 0.5 * swapped_preds
        fnmlp_aug_avg_preds[split_name] = avg_preds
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
    # 8. FRANKEN-NORMAL QUANTILE GBT
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: franken_normal_gbt (%d configs, top-10 median)",
        args.n_fngbt_configs,
    )
    logger.info("=" * 60)

    fngbt_t0 = time.time()

    fngbt_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("Franken-Normal GBT using %d feature columns", len(fngbt_feature_cols))

    # Augment with GBT-specific swap (negates point_diff).
    train_aug_fngbt = _augment_with_swap_gbt(train)
    trainval_aug_fngbt = _augment_with_swap_gbt(trainval)

    X_train_fngbt, y_train_diff_fngbt, y_train_wins_fngbt = _fngbt_prepare_arrays(
        train_aug_fngbt, fngbt_feature_cols,
    )
    X_val_fngbt, y_val_diff_fngbt, y_val_wins_fngbt = _fngbt_prepare_arrays(
        val, fngbt_feature_cols,
    )

    # Sample random configs from the Franken-Normal GBT grid.
    rng_fngbt = np.random.RandomState(44)  # unique seed
    fngbt_all_keys = list(_FNGBT_PARAM_GRID.keys())
    fngbt_all_values = list(_FNGBT_PARAM_GRID.values())
    fngbt_full_grid = list(itertools.product(*fngbt_all_values))
    fngbt_sample_idx = rng_fngbt.choice(
        len(fngbt_full_grid),
        size=min(args.n_fngbt_configs, len(fngbt_full_grid)),
        replace=False,
    )
    fngbt_configs = [
        dict(zip(fngbt_all_keys, fngbt_full_grid[i])) for i in fngbt_sample_idx
    ]
    logger.info(
        "Sampled %d Franken-Normal GBT configs from grid of %d total",
        len(fngbt_configs), len(fngbt_full_grid),
    )

    # Run parallel tuning in subprocess.
    fngbt_results = _fngbt_tune_in_subprocess(
        fngbt_configs,
        X_train_fngbt, y_train_diff_fngbt, y_train_wins_fngbt,
        X_val_fngbt, y_val_diff_fngbt, y_val_wins_fngbt,
        n_original_rows=len(train),
        tuning_patience=_FNGBT_TUNING_PATIENCE,
        n_workers=args.n_workers,
    )

    # Select median config from top-10 (ranked by val_quantile_loss).
    fngbt_median_config = _fngbt_select_median_config(fngbt_results, top_k=10)
    fngbt_median_n_estimators = fngbt_median_config.pop("n_estimators")

    logger.info("Franken-Normal GBT median config: %s", fngbt_median_config)
    logger.info("Franken-Normal GBT median n_estimators: %d", fngbt_median_n_estimators)

    # Retrain on augmented train+val with fixed n_estimators.
    X_trainval_fngbt, y_trainval_diff_fngbt, y_trainval_wins_fngbt = (
        _fngbt_prepare_arrays(trainval_aug_fngbt, fngbt_feature_cols)
    )

    fngbt_retrain_config = dict(fngbt_median_config)
    fngbt_retrain_config["n_estimators"] = fngbt_median_n_estimators

    model_fngbt = FrankenNormalQuantileGBT(
        **fngbt_retrain_config,
        random_state=42,
        patience=fngbt_median_n_estimators,  # effectively no early stopping
    )
    model_fngbt.fit(
        X_trainval_fngbt, y_trainval_diff_fngbt, y_trainval_wins_fngbt,
        n_original_rows=len(trainval),
    )

    # Evaluate using Franken-Normal CDF win probability.
    X_trainval_eval_fngbt, _, y_trainval_wins_eval_fngbt = _fngbt_prepare_arrays(
        trainval, fngbt_feature_cols,
    )
    X_h24_fngbt, _, y_h24_wins_fngbt = _fngbt_prepare_arrays(
        holdout_2024, fngbt_feature_cols,
    )
    X_h25_fngbt, _, y_h25_wins_fngbt = _fngbt_prepare_arrays(
        holdout_2025, fngbt_feature_cols,
    )

    fngbt_wrapper = _FrankenGBTWrapper(model_fngbt)
    fngbt_model_name = "franken_normal_gbt"

    for split_name, X, y in [
        ("in_sample", X_trainval_eval_fngbt, y_trainval_wins_eval_fngbt),
        ("holdout_2024", X_h24_fngbt, y_h24_wins_fngbt),
        ("holdout_2025", X_h25_fngbt, y_h25_wins_fngbt),
    ]:
        metrics = _compute_metrics(fngbt_wrapper.predict_proba(X), y)
        results.append({"model": fngbt_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fngbt_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins_fngbt),
        ("holdout_2025_aug", holdout_2025, y_h25_wins_fngbt),
    ]:
        avg_preds = _augmented_avg_predictions_gbt(
            fngbt_wrapper, holdout_df, fngbt_feature_cols,
        )
        metrics = _compute_metrics(avg_preds, y_true)
        results.append({"model": fngbt_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fngbt_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    fngbt_elapsed = time.time() - fngbt_t0
    logger.info(
        "Franken-Normal GBT complete (%.1fs / %.1f min)",
        fngbt_elapsed, fngbt_elapsed / 60,
    )

    # ==================================================================
    # 9. UNCONSTRAINED QUANTILE MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: unconstrained_quantile_mlp (%d configs, top-5 median)",
        args.n_uqmlp_configs,
    )
    logger.info("=" * 60)

    uqmlp_t0 = time.time()
    uqmlp_model_name = "unconstrained_quantile_mlp"

    uqmlp_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("UQMLP using %d feature columns", len(uqmlp_feature_cols))

    # Extract raw arrays (reuse augmented data from FNMLP section).
    train_aug_uqmlp = _augment_with_swap_gbt(train)
    trainval_aug_uqmlp = _augment_with_swap_gbt(trainval)

    def _uqmlp_extract(df_: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = [c for c in uqmlp_feature_cols if c in df_.columns]
        X_ = df_[cols].to_numpy(dtype=np.float64)
        y_diff_ = df_["point_diff"].to_numpy(dtype=np.float64)
        y_wins_ = df_["target_a_wins"].to_numpy(dtype=np.float64)
        return X_, y_diff_, y_wins_

    X_train_raw_uqmlp, y_train_diff_uqmlp, y_train_wins_uqmlp = _uqmlp_extract(
        train_aug_uqmlp,
    )
    X_val_raw_uqmlp, y_val_diff_uqmlp, y_val_wins_uqmlp = _uqmlp_extract(val)

    # Fit preprocessor on augmented train.
    preproc_tune_uqmlp = FNMLPPreprocessor()
    X_train_uqmlp = preproc_tune_uqmlp.fit_transform(X_train_raw_uqmlp)
    X_val_uqmlp = preproc_tune_uqmlp.transform(X_val_raw_uqmlp)
    uqmlp_input_dim = preproc_tune_uqmlp.effective_input_dim

    # Sample configs.
    rng_uqmlp = np.random.RandomState(43)
    uq_keys = list(_UQMLP_PARAM_GRID.keys())
    uq_values = list(_UQMLP_PARAM_GRID.values())
    uq_full_grid = list(itertools.product(*uq_values))
    uq_sample_idx = rng_uqmlp.choice(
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
        torch.manual_seed(fnmlp_seed)
        np.random.seed(fnmlp_seed)

        model_uq = UnconstrainedQuantileMLP(
            input_dim=uqmlp_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_uq = UnconstrainedQuantileTrainer(
            model=model_uq,
            device=fnmlp_device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            ordering_penalty_weight=cfg["ordering_penalty_weight"],
            lr=cfg["lr"],
            max_epochs=_UQMLP_MAX_EPOCHS,
            patience=_UQMLP_PATIENCE,
        )
        result_uq = trainer_uq.train_with_early_stopping(
            X_train_uqmlp, y_train_diff_uqmlp,
            X_val_uqmlp, y_val_diff_uqmlp,
        )
        val_eval_uq = trainer_uq.evaluate(
            X_val_uqmlp, y_val_diff_uqmlp, y_val_wins_uqmlp,
        )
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
    X_trainval_raw_uqmlp, y_trainval_diff_uqmlp, _ = _uqmlp_extract(trainval_aug_uqmlp)
    preproc_final_uqmlp = FNMLPPreprocessor()
    X_trainval_uqmlp = preproc_final_uqmlp.fit_transform(X_trainval_raw_uqmlp)
    uqmlp_input_dim_final = preproc_final_uqmlp.effective_input_dim

    import math as _math_uq
    n_retrain_uqmlp = max(1, int(_math_uq.ceil(
        median_epoch_uq * len(train_aug_uqmlp) / max(len(trainval_aug_uqmlp), 1)
    )))
    logger.info(
        "UQMLP retrain: %d epochs (scaled from %d)",
        n_retrain_uqmlp, median_epoch_uq,
    )

    torch.manual_seed(fnmlp_seed)
    np.random.seed(fnmlp_seed)
    model_uq_final = UnconstrainedQuantileMLP(
        input_dim=uqmlp_input_dim_final,
        hidden_dims=selected_uq["hidden_dims"],
        dropout=selected_uq["dropout"],
    )
    trainer_uq_final = UnconstrainedQuantileTrainer(
        model=model_uq_final,
        device=fnmlp_device,
        l1_lambda=selected_uq["l1_lambda"],
        l2_lambda=selected_uq["l2_lambda"],
        ordering_penalty_weight=selected_uq["ordering_penalty_weight"],
        lr=selected_uq["lr"],
        max_epochs=n_retrain_uqmlp,
    )
    trainer_uq_final.retrain(X_trainval_uqmlp, y_trainval_diff_uqmlp, n_retrain_uqmlp)

    uqmlp_wrapper = _QuantileMLPWrapper(trainer_uq_final)

    # Phase 3: Evaluate.
    X_trainval_eval_raw_uqmlp, _, y_trainval_wins_eval_uqmlp = _uqmlp_extract(trainval)
    X_trainval_eval_uqmlp = preproc_final_uqmlp.transform(X_trainval_eval_raw_uqmlp)

    X_h24_raw_uqmlp, _, y_h24_wins_uqmlp = _uqmlp_extract(holdout_2024)
    X_h24_uqmlp = preproc_final_uqmlp.transform(X_h24_raw_uqmlp)

    X_h25_raw_uqmlp, _, y_h25_wins_uqmlp = _uqmlp_extract(holdout_2025)
    X_h25_uqmlp = preproc_final_uqmlp.transform(X_h25_raw_uqmlp)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_uqmlp, y_trainval_wins_eval_uqmlp),
        ("holdout_2024", X_h24_uqmlp, y_h24_wins_uqmlp),
        ("holdout_2025", X_h25_uqmlp, y_h25_wins_uqmlp),
    ]:
        preds = uqmlp_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": uqmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            uqmlp_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    uqmlp_aug_avg_preds: dict[str, np.ndarray] = {}
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins_uqmlp),
        ("holdout_2025_aug", holdout_2025, y_h25_wins_uqmlp),
    ]:
        aug_df = _augment_with_swap_gbt(holdout_df)
        N_orig = len(holdout_df)
        X_aug_raw, _, _ = _uqmlp_extract(aug_df)
        X_aug_pp = preproc_final_uqmlp.transform(X_aug_raw)
        preds_all = uqmlp_wrapper.predict_proba(X_aug_pp)
        canonical_preds = preds_all[:N_orig]
        swapped_preds = 1.0 - preds_all[N_orig:]
        avg_preds = 0.5 * canonical_preds + 0.5 * swapped_preds
        uqmlp_aug_avg_preds[split_name] = avg_preds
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
    # 10. MLP FUZZY CLASSIFIER
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: fuzzy_classifier_m1 (%d configs, top-5 median)",
        args.n_fuzzy_configs,
    )
    logger.info("=" * 60)

    fuzzy_t0 = time.time()
    fuzzy_model_name = "fuzzy_classifier_m2"

    fuzzy_feature_cols = [c for c in _INCREASED_FEATURE_SET_COLS if c in train.columns]
    logger.info("Fuzzy Classifier using %d feature columns", len(fuzzy_feature_cols))

    train_aug_fuzzy = _augment_with_swap_gbt(train)
    trainval_aug_fuzzy = _augment_with_swap_gbt(trainval)

    def _fuzzy_extract(
        df_: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = [c for c in fuzzy_feature_cols if c in df_.columns]
        X_ = df_[cols].to_numpy(dtype=np.float64)
        y_diff_ = df_["point_diff"].to_numpy(dtype=np.float64)
        y_wins_ = df_["target_a_wins"].to_numpy(dtype=np.float64)
        return X_, y_diff_, y_wins_

    X_train_raw_fuzzy, _, y_train_wins_fuzzy = _fuzzy_extract(train_aug_fuzzy)
    X_val_raw_fuzzy, _, y_val_wins_fuzzy = _fuzzy_extract(val)

    # Fit preprocessor on augmented train.
    preproc_tune_fuzzy = FNMLPPreprocessor()
    X_train_fuzzy = preproc_tune_fuzzy.fit_transform(X_train_raw_fuzzy)
    X_val_fuzzy = preproc_tune_fuzzy.transform(X_val_raw_fuzzy)
    fuzzy_input_dim = preproc_tune_fuzzy.effective_input_dim

    # Sample configs.
    rng_fuzzy = np.random.RandomState(44)
    fz_keys = list(_FUZZY_PARAM_GRID.keys())
    fz_values = list(_FUZZY_PARAM_GRID.values())
    fz_full_grid = list(itertools.product(*fz_values))
    fz_sample_idx = rng_fuzzy.choice(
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
        torch.manual_seed(fnmlp_seed)
        np.random.seed(fnmlp_seed)

        model_fz = FuzzyClassifierMLP(
            input_dim=fuzzy_input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )
        trainer_fz = FuzzyClassifierTrainer(
            model=model_fz,
            device=fnmlp_device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            penalty_weight=cfg["penalty_weight"],
            max_epochs=_FUZZY_MAX_EPOCHS,
            patience=_FUZZY_PATIENCE,
        )
        result_fz = trainer_fz.train_with_early_stopping(
            X_train_fuzzy, y_train_wins_fuzzy,
            X_val_fuzzy, y_val_wins_fuzzy,
        )
        # Evaluate using method 1 for Brier score.
        fz_wrapper_tune = _FuzzyClassifierWrapper(trainer_fz, method=2)
        val_preds_fz = fz_wrapper_tune.predict_proba(X_val_fuzzy)
        val_brier_fz = float(np.mean((val_preds_fz - y_val_wins_fuzzy) ** 2))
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
    X_trainval_raw_fuzzy, _, y_trainval_wins_fuzzy = _fuzzy_extract(trainval_aug_fuzzy)
    preproc_final_fuzzy = FNMLPPreprocessor()
    X_trainval_fuzzy = preproc_final_fuzzy.fit_transform(X_trainval_raw_fuzzy)
    fuzzy_input_dim_final = preproc_final_fuzzy.effective_input_dim

    import math as _math_fz
    n_retrain_fuzzy = max(1, int(_math_fz.ceil(
        median_epoch_fz * len(train_aug_fuzzy) / max(len(trainval_aug_fuzzy), 1)
    )))
    logger.info(
        "Fuzzy retrain: %d epochs (scaled from %d)",
        n_retrain_fuzzy, median_epoch_fz,
    )

    torch.manual_seed(fnmlp_seed)
    np.random.seed(fnmlp_seed)
    model_fz_final = FuzzyClassifierMLP(
        input_dim=fuzzy_input_dim_final,
        hidden_dims=selected_fz["hidden_dims"],
        dropout=selected_fz["dropout"],
    )
    trainer_fz_final = FuzzyClassifierTrainer(
        model=model_fz_final,
        device=fnmlp_device,
        l1_lambda=selected_fz["l1_lambda"],
        l2_lambda=selected_fz["l2_lambda"],
        lr=selected_fz["lr"],
        penalty_weight=selected_fz["penalty_weight"],
        max_epochs=n_retrain_fuzzy,
    )
    trainer_fz_final.retrain(X_trainval_fuzzy, y_trainval_wins_fuzzy, n_retrain_fuzzy)

    fuzzy_wrapper = _FuzzyClassifierWrapper(trainer_fz_final, method=2)

    # Phase 3: Evaluate.
    X_trainval_eval_raw_fuzzy, _, y_trainval_wins_eval_fuzzy = _fuzzy_extract(trainval)
    X_trainval_eval_fuzzy = preproc_final_fuzzy.transform(X_trainval_eval_raw_fuzzy)

    X_h24_raw_fuzzy, _, y_h24_wins_fuzzy = _fuzzy_extract(holdout_2024)
    X_h24_fuzzy = preproc_final_fuzzy.transform(X_h24_raw_fuzzy)

    X_h25_raw_fuzzy, _, y_h25_wins_fuzzy = _fuzzy_extract(holdout_2025)
    X_h25_fuzzy = preproc_final_fuzzy.transform(X_h25_raw_fuzzy)

    for split_name, X_eval, y_eval in [
        ("in_sample", X_trainval_eval_fuzzy, y_trainval_wins_eval_fuzzy),
        ("holdout_2024", X_h24_fuzzy, y_h24_wins_fuzzy),
        ("holdout_2025", X_h25_fuzzy, y_h25_wins_fuzzy),
    ]:
        preds = fuzzy_wrapper.predict_proba(X_eval)
        metrics = _compute_metrics(preds, y_eval)
        results.append({"model": fuzzy_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            fuzzy_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # Augmented averaging for holdout sets.
    fuzzy_aug_avg_preds: dict[str, np.ndarray] = {}
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24_wins_fuzzy),
        ("holdout_2025_aug", holdout_2025, y_h25_wins_fuzzy),
    ]:
        aug_df = _augment_with_swap_gbt(holdout_df)
        N_orig = len(holdout_df)
        X_aug_raw, _, _ = _fuzzy_extract(aug_df)
        X_aug_pp = preproc_final_fuzzy.transform(X_aug_raw)
        preds_all = fuzzy_wrapper.predict_proba(X_aug_pp)
        canonical_preds = preds_all[:N_orig]
        swapped_preds = 1.0 - preds_all[N_orig:]
        avg_preds = 0.5 * canonical_preds + 0.5 * swapped_preds
        fuzzy_aug_avg_preds[split_name] = avg_preds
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
    # 11. EQUAL-WEIGHTED MLP ENSEMBLE
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Computing: mlp_ensemble (equal-weighted average of 3 MLPs)")
    logger.info("=" * 60)

    ensemble_model_name = "mlp_ensemble"

    for split_name, y_true in [
        ("holdout_2024_aug", y_h24_wins_fnmlp),
        ("holdout_2025_aug", y_h25_wins_fnmlp),
    ]:
        ensemble_preds = (
            fnmlp_aug_avg_preds[split_name]
            + uqmlp_aug_avg_preds[split_name]
            + fuzzy_aug_avg_preds[split_name]
        ) / 3.0
        metrics = _compute_metrics(ensemble_preds, y_true)
        results.append({"model": ensemble_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — Brier: %.4f  LogLoss: %.4f  Acc: %.4f",
            ensemble_model_name, split_name,
            metrics["brier"], metrics["log_loss"], metrics["accuracy"],
        )

    # ==================================================================
    # 12. Write results
    # ==================================================================
    results_path = _OUTPUT_DIR / "results.txt"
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
        logger.exception("Holdout evaluation failed!")
        sys.exit(1)
