"""Holdout evaluation for point-differential side-challenge models.

Trains MAE residual boosted, Franken-Normal MLP, and XGBoost MAE models on a
70/30 season-level train/val split (excluding 2020, 2024, 2025), then evaluates
on 2024 and 2025 holdout data.  Also reports an ensemble (simple average of the
three models' predictions).

For each model, reports five splits:
  - in_sample          : non-augmented train+val
  - holdout_2024       : non-augmented holdout 2024
  - holdout_2025       : non-augmented holdout 2025
  - holdout_2024_aug   : augmented-average holdout 2024
  - holdout_2025_aug   : augmented-average holdout 2025

Metrics: MAE, MSE, Accuracy (sign agreement, excluding exact ties).

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/run_holdout_evaluation_point_diff.py \
    [--n-mae-configs 40] [--n-xgb-configs 60] [--n-fnmlp-configs 30] \
    [--device cpu]

Outputs:
    src/stage_2_models/out_of_sample_point_differential_performance/results.txt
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

from src.stage_2_models.benchmark_models import (  # noqa: E402
    _INCREASED_FEATURE_SET_COLS,
)
from src.stage_2_models.mae_point_diff.model import MAEPointDiffModel  # noqa: E402
from src.stage_2_models.xgb_mae_point_diff.model import XGBMAEPointDiffModel  # noqa: E402
from src.stage_2_models.franken_normal_mlp.model import FrankenNormalMLP  # noqa: E402
from src.stage_2_models.franken_normal_mlp.training import (  # noqa: E402
    FeaturePreprocessor as FNMLPPreprocessor,
    FrankenNormalTrainer,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)
from scripts.train_stage2_franken_normal_mlp import (  # noqa: E402
    _PARAM_GRID as _FNMLP_PARAM_GRID,
    _TUNING_MAX_EPOCHS as _FNMLP_MAX_EPOCHS,
    _TUNING_PATIENCE as _FNMLP_PATIENCE,
    _select_best_config as _fnmlp_select_best_config,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OUTPUT_DIR = Path("src/stage_2_models/out_of_sample_point_differential_performance")
_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)
_SEED: int = 42


# ---------------------------------------------------------------------------
# Data splitting (mirrors run_holdout_evaluation.py)
# ---------------------------------------------------------------------------


def _split_holdout_data(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train, val, holdout_2024, holdout_2025.

    Parameters
    ----------
    df : DataFrame
        Full Stage 2 dataset with point_diff column.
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
        "Data split — Train: %d rows (%d seasons) | "
        "Val: %d rows (%d seasons) | "
        "Holdout 2024: %d rows | Holdout 2025: %d rows",
        len(train), len(train_seasons),
        len(val), len(val_seasons),
        len(holdout_2024), len(holdout_2025),
    )
    return train, val, holdout_2024, holdout_2025


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to get point differential."""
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
    """Augment by appending A/B-swapped copies, negating point_diff."""
    swapped = _build_swapped_df(df)
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()
    return pd.concat([df, swapped], ignore_index=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_pd_metrics(
    preds: np.ndarray, y_true: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, and sign-agreement accuracy for point differential.

    Parameters
    ----------
    preds : ndarray, shape (N,)
        Predicted point differential (TeamA - TeamB).
    y_true : ndarray, shape (N,)
        Actual point differential.

    Returns
    -------
    dict with keys mae, mse, accuracy.
    """
    mae = float(np.mean(np.abs(preds - y_true)))
    mse = float(np.mean((preds - y_true) ** 2))

    nonzero = y_true != 0
    if np.any(nonzero):
        accuracy = float(np.mean(np.sign(preds[nonzero]) == np.sign(y_true[nonzero])))
    else:
        accuracy = 0.0

    return {"mae": mae, "mse": mse, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Augmented averaging for point differential
# ---------------------------------------------------------------------------


def _augmented_avg_point_diff(
    predict_fn: callable,
    holdout_df: pd.DataFrame,
    prepare_fn: callable,
) -> np.ndarray:
    """Compute denoised point-diff predictions by averaging canonical + negated-swapped.

    For point differential, swapping A/B negates the prediction (not 1.0 - pred
    as for win probability).

    Parameters
    ----------
    predict_fn : callable
        Function that takes feature matrix → 1D array of point-diff predictions.
    holdout_df : DataFrame
        Non-augmented holdout data.
    prepare_fn : callable
        Function that takes a DataFrame → feature matrix (ndarray).

    Returns
    -------
    averaged : ndarray, shape (N,)
        Denoised predictions for the N original games.
    """
    aug_df = _augment_with_swap(holdout_df)
    N = len(holdout_df)
    X_aug = prepare_fn(aug_df)
    preds_all = predict_fn(X_aug)
    canonical_preds = preds_all[:N]
    swapped_preds = -preds_all[N:]  # negate for point differential
    return 0.5 * canonical_preds + 0.5 * swapped_preds


# ---------------------------------------------------------------------------
# Results writer
# ---------------------------------------------------------------------------


def _write_results(results: list[dict], output_path: Path) -> None:
    """Write formatted results table to a text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "HOLDOUT EVALUATION — POINT DIFFERENTIAL MODELS",
        "=" * 90,
        "",
        f"{'Model':<35}{'Split':<22}{'MAE':>10}{'MSE':>14}{'Accuracy':>10}",
        "-" * 91,
    ]

    for r in results:
        lines.append(
            f"{r['model']:<35}{r['split']:<22}"
            f"{r['mae']:>10.4f}{r['mse']:>14.4f}{r['accuracy']:>10.4f}"
        )

    output_path.write_text("\n".join(lines) + "\n")
    logger.info("Results written to %s", output_path)


# ---------------------------------------------------------------------------
# FNMLP helpers
# ---------------------------------------------------------------------------


def _fnmlp_extract(
    df: pd.DataFrame, feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix and point_diff from a DataFrame."""
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_diff = df["point_diff"].to_numpy(dtype=np.float64)
    return X, y_diff


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Holdout evaluation for point-differential side-challenge models."
    )
    parser.add_argument(
        "--n-mae-configs", type=int, default=40,
        help="Number of MAE residual boosted HP configs (default: 40).",
    )
    parser.add_argument(
        "--n-xgb-configs", type=int, default=60,
        help="Number of XGBoost MAE HP configs (default: 60).",
    )
    parser.add_argument(
        "--n-fnmlp-configs", type=int, default=30,
        help="Number of Franken-Normal MLP HP configs (default: 30).",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device for Franken-Normal MLP (default: cpu).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()
    device = torch.device(args.device)

    logger.info(
        "Settings: n_mae_configs=%d, n_xgb_configs=%d, n_fnmlp_configs=%d, device=%s",
        args.n_mae_configs, args.n_xgb_configs, args.n_fnmlp_configs, device,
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
    logger.info(
        "Splits — train: %d | val: %d | trainval: %d | h2024: %d | h2025: %d",
        len(train), len(val), len(trainval), len(holdout_2024), len(holdout_2025),
    )

    # Augmented versions
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)
    logger.info(
        "After augmentation — train: %d->%d | trainval: %d->%d",
        len(train), len(train_aug), len(trainval), len(trainval_aug),
    )

    feature_cols = [c for c in _FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    results: list[dict] = []

    # Storage for per-model predictions (for ensemble)
    # Keys: model_name → dict[split_name → preds_array]
    model_predictions: dict[str, dict[str, np.ndarray]] = {}

    # ==================================================================
    # 3. MAE RESIDUAL BOOSTED
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: mae_residual_boosted_pd (%d configs)", args.n_mae_configs)
    logger.info("=" * 60)
    mae_t0 = time.time()
    mae_model_name = "mae_residual_boosted_pd"

    model_mae = MAEPointDiffModel(
        random_state=_SEED,
        n_search_iter=args.n_mae_configs,
    )
    model_mae.get_feature_cols(train)
    model_mae.fit_imputer(trainval)

    X_train_aug_mae = model_mae.prepare_X(train_aug)
    y_train_aug_mae = train_aug["point_diff"].to_numpy(dtype=np.float64)
    X_val_mae = model_mae.prepare_X(val)
    y_val_mae = val["point_diff"].to_numpy(dtype=np.float64)

    # Phase 1: Tune
    logger.info("Tuning %s on augmented train → non-augmented val...", mae_model_name)
    best_params_mae = model_mae.tune(X_train_aug_mae, y_train_aug_mae, X_val_mae, y_val_mae)
    logger.info("%s best params: %s", mae_model_name, best_params_mae)

    # Phase 2: Retrain on augmented train+val
    logger.info("Retraining %s on augmented train+val...", mae_model_name)
    X_trainval_aug_mae = model_mae.prepare_X(trainval_aug)
    y_trainval_aug_mae = trainval_aug["point_diff"].to_numpy(dtype=np.float64)
    model_mae.fit(X_trainval_aug_mae, y_trainval_aug_mae, params=best_params_mae)

    # Phase 3: Evaluate
    X_trainval_mae = model_mae.prepare_X(trainval)
    y_trainval_mae = trainval["point_diff"].to_numpy(dtype=np.float64)
    X_h24_mae = model_mae.prepare_X(holdout_2024)
    y_h24 = holdout_2024["point_diff"].to_numpy(dtype=np.float64)
    X_h25_mae = model_mae.prepare_X(holdout_2025)
    y_h25 = holdout_2025["point_diff"].to_numpy(dtype=np.float64)

    mae_preds: dict[str, np.ndarray] = {}

    for split_name, X, y in [
        ("in_sample", X_trainval_mae, y_trainval_mae),
        ("holdout_2024", X_h24_mae, y_h24),
        ("holdout_2025", X_h25_mae, y_h25),
    ]:
        preds = model_mae.predict(X)
        mae_preds[split_name] = preds
        metrics = _compute_pd_metrics(preds, y)
        results.append({"model": mae_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            mae_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # Augmented averaging
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _augmented_avg_point_diff(
            model_mae.predict, holdout_df, model_mae.prepare_X,
        )
        mae_preds[split_name] = avg_preds
        metrics = _compute_pd_metrics(avg_preds, y_true)
        results.append({"model": mae_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            mae_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    model_predictions[mae_model_name] = mae_preds
    logger.info("%s complete (%.1fs)", mae_model_name, time.time() - mae_t0)

    # ==================================================================
    # 4. XGBOOST MAE POINT DIFF
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: xgb_mae_point_diff (%d configs)", args.n_xgb_configs)
    logger.info("=" * 60)
    xgb_t0 = time.time()
    xgb_model_name = "xgb_mae_point_diff"

    model_xgb = XGBMAEPointDiffModel(
        random_state=_SEED,
        n_search_iter=args.n_xgb_configs,
    )
    model_xgb.get_feature_cols(train)

    X_train_aug_xgb = model_xgb.prepare_X(train_aug)
    y_train_aug_xgb = train_aug["point_diff"].to_numpy(dtype=np.float64)
    X_val_xgb = model_xgb.prepare_X(val)
    y_val_xgb = val["point_diff"].to_numpy(dtype=np.float64)

    # Phase 1: Tune
    logger.info("Tuning %s on augmented train → non-augmented val...", xgb_model_name)
    best_params_xgb = model_xgb.tune(X_train_aug_xgb, y_train_aug_xgb, X_val_xgb, y_val_xgb)
    logger.info("%s best params: %s", xgb_model_name, best_params_xgb)

    # Phase 2: Retrain on augmented train+val
    logger.info("Retraining %s on augmented train+val...", xgb_model_name)
    X_trainval_aug_xgb = model_xgb.prepare_X(trainval_aug)
    y_trainval_aug_xgb = trainval_aug["point_diff"].to_numpy(dtype=np.float64)
    model_xgb.fit(X_trainval_aug_xgb, y_trainval_aug_xgb, params=best_params_xgb)

    # Phase 3: Evaluate
    X_trainval_xgb = model_xgb.prepare_X(trainval)
    y_trainval_xgb = trainval["point_diff"].to_numpy(dtype=np.float64)
    X_h24_xgb = model_xgb.prepare_X(holdout_2024)
    X_h25_xgb = model_xgb.prepare_X(holdout_2025)

    xgb_preds: dict[str, np.ndarray] = {}

    for split_name, X, y in [
        ("in_sample", X_trainval_xgb, y_trainval_xgb),
        ("holdout_2024", X_h24_xgb, y_h24),
        ("holdout_2025", X_h25_xgb, y_h25),
    ]:
        preds = model_xgb.predict(X)
        xgb_preds[split_name] = preds
        metrics = _compute_pd_metrics(preds, y)
        results.append({"model": xgb_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            xgb_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # Augmented averaging
    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _augmented_avg_point_diff(
            model_xgb.predict, holdout_df, model_xgb.prepare_X,
        )
        xgb_preds[split_name] = avg_preds
        metrics = _compute_pd_metrics(avg_preds, y_true)
        results.append({"model": xgb_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            xgb_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    model_predictions[xgb_model_name] = xgb_preds
    logger.info("%s complete (%.1fs)", xgb_model_name, time.time() - xgb_t0)

    # ==================================================================
    # 5. FRANKEN-NORMAL MLP (point-diff via mu parameter)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: franken_normal_mlp (%d configs)", args.n_fnmlp_configs)
    logger.info("=" * 60)
    fnmlp_t0 = time.time()
    fnmlp_model_name = "franken_normal_mlp"
    fnmlp_seed = _SEED

    fnmlp_feature_cols = [c for c in _FEATURE_COLS if c in train.columns]

    # Extract raw arrays
    X_train_aug_raw_fn, y_train_aug_diff_fn = _fnmlp_extract(train_aug, fnmlp_feature_cols)
    X_val_raw_fn, y_val_diff_fn = _fnmlp_extract(val, fnmlp_feature_cols)
    y_val_wins_fn = val["target_a_wins"].to_numpy(dtype=np.float64)

    # Preprocess: impute NaN + z-score (fit on augmented train)
    preproc_fn = FNMLPPreprocessor()
    X_train_aug_fn = preproc_fn.fit_transform(X_train_aug_raw_fn)
    X_val_fn = preproc_fn.transform(X_val_raw_fn)
    fnmlp_input_dim = preproc_fn.effective_input_dim

    # Sample HP configs
    rng_fn = np.random.RandomState(fnmlp_seed)
    fnmlp_all_keys = list(_FNMLP_PARAM_GRID.keys())
    fnmlp_all_values = list(_FNMLP_PARAM_GRID.values())
    fnmlp_full_grid = list(itertools.product(*fnmlp_all_values))
    fnmlp_sample_idx = rng_fn.choice(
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

    # Phase 1: Tune (early stopping on val quantile loss, select by val Brier)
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
            device=device,
            l1_lambda=cfg["l1_lambda"],
            l2_lambda=cfg["l2_lambda"],
            lr=cfg["lr"],
            max_epochs=_FNMLP_MAX_EPOCHS,
            patience=_FNMLP_PATIENCE,
        )
        result_fn = trainer_fn.train_with_early_stopping(
            X_train_aug_fn, y_train_aug_diff_fn,
            X_val_fn, y_val_diff_fn,
        )
        val_eval_fn = trainer_fn.evaluate(
            X_val_fn, y_val_diff_fn, y_val_wins_fn,
        )
        val_brier_fn = val_eval_fn["brier"]
        best_epoch_fn = result_fn["best_epoch"]
        logger.info(
            "    → val_brier=%.4f  best_epoch=%d", val_brier_fn, best_epoch_fn,
        )
        fnmlp_tune_results.append((cfg, val_brier_fn, best_epoch_fn))

    selected_fnmlp, median_best_epoch_fn = _fnmlp_select_best_config(
        fnmlp_tune_results, top_k=5,
    )
    logger.info("Franken-Normal MLP selected config: %s", selected_fnmlp)
    logger.info("Franken-Normal MLP median best_epoch: %d", median_best_epoch_fn)

    # Phase 2: Retrain on augmented train+val with scaled epochs
    X_trainval_aug_raw_fn, y_trainval_aug_diff_fn = _fnmlp_extract(
        trainval_aug, fnmlp_feature_cols,
    )

    preproc_final_fn = FNMLPPreprocessor()
    X_trainval_aug_fn = preproc_final_fn.fit_transform(X_trainval_aug_raw_fn)
    fnmlp_input_dim_final = preproc_final_fn.effective_input_dim

    n_retrain_epochs_fn = max(1, int(math.ceil(
        median_best_epoch_fn * len(train_aug) / max(len(trainval_aug), 1)
    )))
    logger.info(
        "Franken-Normal MLP retrain: %d epochs (scaled from %d)",
        n_retrain_epochs_fn, median_best_epoch_fn,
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
        device=device,
        l1_lambda=selected_fnmlp["l1_lambda"],
        l2_lambda=selected_fnmlp["l2_lambda"],
        lr=selected_fnmlp["lr"],
        max_epochs=n_retrain_epochs_fn,
    )
    trainer_fnmlp_final.retrain(
        X_trainval_aug_fn, y_trainval_aug_diff_fn, n_retrain_epochs_fn,
    )

    # Phase 3: Evaluate using mu (median of Franken-Normal) as point-diff prediction
    fnmlp_preds: dict[str, np.ndarray] = {}

    X_trainval_eval_raw_fn, y_trainval_diff_eval_fn = _fnmlp_extract(trainval, fnmlp_feature_cols)
    X_trainval_eval_fn = preproc_final_fn.transform(X_trainval_eval_raw_fn)

    X_h24_raw_fn, _ = _fnmlp_extract(holdout_2024, fnmlp_feature_cols)
    X_h24_fn = preproc_final_fn.transform(X_h24_raw_fn)

    X_h25_raw_fn, _ = _fnmlp_extract(holdout_2025, fnmlp_feature_cols)
    X_h25_fn = preproc_final_fn.transform(X_h25_raw_fn)

    for split_name, X, y in [
        ("in_sample", X_trainval_eval_fn, y_trainval_mae),
        ("holdout_2024", X_h24_fn, y_h24),
        ("holdout_2025", X_h25_fn, y_h25),
    ]:
        mu_preds = trainer_fnmlp_final.predict_params(X)["mu"]
        fnmlp_preds[split_name] = mu_preds
        metrics = _compute_pd_metrics(mu_preds, y)
        results.append({"model": fnmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            fnmlp_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # Augmented averaging for FNMLP (point diff via mu)
    def _fnmlp_predict_mu(X: np.ndarray) -> np.ndarray:
        return trainer_fnmlp_final.predict_params(X)["mu"]

    def _fnmlp_prepare(df_in: pd.DataFrame) -> np.ndarray:
        X_raw, _ = _fnmlp_extract(df_in, fnmlp_feature_cols)
        return preproc_final_fn.transform(X_raw)

    for split_name, holdout_df, y_true in [
        ("holdout_2024_aug", holdout_2024, y_h24),
        ("holdout_2025_aug", holdout_2025, y_h25),
    ]:
        avg_preds = _augmented_avg_point_diff(
            _fnmlp_predict_mu, holdout_df, _fnmlp_prepare,
        )
        fnmlp_preds[split_name] = avg_preds
        metrics = _compute_pd_metrics(avg_preds, y_true)
        results.append({"model": fnmlp_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            fnmlp_model_name, split_name, metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    model_predictions[fnmlp_model_name] = fnmlp_preds
    logger.info(
        "Franken-Normal MLP complete (%.1fs / %.1f min)",
        time.time() - fnmlp_t0, (time.time() - fnmlp_t0) / 60,
    )

    # ==================================================================
    # 6. ENSEMBLE (simple average of 3 models)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Computing: ensemble (average of 3 models)")
    logger.info("=" * 60)

    ensemble_model_name = "ensemble_avg_3"
    component_names = [mae_model_name, xgb_model_name, fnmlp_model_name]

    split_targets = {
        "in_sample": y_trainval_mae,
        "holdout_2024": y_h24,
        "holdout_2025": y_h25,
        "holdout_2024_aug": y_h24,
        "holdout_2025_aug": y_h25,
    }

    for split_name, y_true in split_targets.items():
        component_preds = [
            model_predictions[name][split_name] for name in component_names
        ]
        ensemble_preds = np.mean(component_preds, axis=0)
        metrics = _compute_pd_metrics(ensemble_preds, y_true)
        results.append({"model": ensemble_model_name, "split": split_name, **metrics})
        logger.info(
            "%s %s — MAE: %.4f  MSE: %.4f  Acc: %.4f",
            ensemble_model_name, split_name,
            metrics["mae"], metrics["mse"], metrics["accuracy"],
        )

    # ==================================================================
    # 7. Write results
    # ==================================================================
    output_path = _OUTPUT_DIR / "results.txt"
    _write_results(results, output_path)

    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("All results saved to %s", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Holdout evaluation (point diff) failed!")
        sys.exit(1)
