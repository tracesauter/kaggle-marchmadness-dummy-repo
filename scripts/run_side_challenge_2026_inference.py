"""Side-challenge 2026 inference: ensemble point-differential predictions.

Trains an ensemble of 3 models (MAEPointDiffModel, XGBMAEPointDiffModel,
FrankenNormalMLP) on ALL historical tournament data (including former holdout
seasons 2023-2025), using a 70/30 season-level train/val split for
hyperparameter tuning.

Training protocol:
  - Tune each model on augmented train → non-augmented val
  - Select optimal hyperparameters (median of top-K)
  - Retrain final models on augmented trainval (= all data)

Inference:
  - Load pre-built 2026 feature dataset (data/stage2_inference_2026.parquet)
  - Predict on canonical + A/B-swapped orderings; average for denoising
  - Ensemble the 3 models' denoised predictions (simple average)
  - Write side_challenge_2026_submissions.csv

Sign convention: point_diff = TeamA_score - TeamB_score (TeamA = lower ID).
Swapping A/B inverts the sign, so swapped predictions are negated before averaging.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \\
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \\
    scripts/run_side_challenge_2026_inference.py \\
    [--n-mae-configs 40] [--n-xgb-configs 60] [--n-fnmlp-configs 30] \\
    [--device cpu]

Outputs:
    side_challenge_2026_submissions.csv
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

_OUTPUT_CSV = Path("side_challenge_2026_submissions.csv")
_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)
_SEED: int = 42


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to add point_diff.

    point_diff = TeamA_score - TeamB_score (TeamA = lower ID), consistent
    with the canonical orientation used throughout the pipeline.
    """
    m_tourney = pd.read_csv(Path("data/MNCAATourneyCompactResults.csv"))
    w_tourney = pd.read_csv(Path("data/WNCAATourneyCompactResults.csv"))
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


def _split_train_val(
    df: pd.DataFrame,
    random_state: int = _SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split all non-2020 data into 70% train / 30% val by season.

    Includes ALL seasons 1985-2025 (including former holdout 2023-2025) so
    that the final models are trained on the maximum available data.
    """
    pool = df[df["Season"] != 2020].copy()

    seasons = np.array(sorted(pool["Season"].unique()))
    rng = np.random.default_rng(random_state)
    rng.shuffle(seasons)

    n_train = int(len(seasons) * 0.70)
    train_seasons = set(seasons[:n_train].tolist())
    val_seasons = set(seasons[n_train:].tolist())

    train = pool[pool["Season"].isin(train_seasons)].copy().reset_index(drop=True)
    val = pool[pool["Season"].isin(val_seasons)].copy().reset_index(drop=True)

    logger.info(
        "Data split — Train: %d rows (%d seasons) | Val: %d rows (%d seasons)",
        len(train), len(train_seasons),
        len(val), len(val_seasons),
    )
    logger.info("Train seasons: %s", sorted(train_seasons))
    logger.info("Val seasons:   %s", sorted(val_seasons))
    return train, val


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_pd_metrics(
    preds: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, and sign-agreement accuracy for point differential."""
    mae = float(np.mean(np.abs(preds - y_true)))
    mse = float(np.mean((preds - y_true) ** 2))

    nonzero = y_true != 0
    accuracy = (
        float(np.mean(np.sign(preds[nonzero]) == np.sign(y_true[nonzero])))
        if np.any(nonzero)
        else 0.0
    )
    return {"mae": mae, "mse": mse, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Augmented-average inference for point differential
# ---------------------------------------------------------------------------


def _augmented_avg_pd_inference(
    predict_fn: callable,
    df_inf: pd.DataFrame,
    prepare_fn: callable,
) -> np.ndarray:
    """Denoise point-diff predictions by averaging canonical + negated-swapped.

    For point differential, swapping A/B negates the prediction (since we now
    predict from B's perspective).  The denoised estimate from A's perspective
    is therefore:

        avg = 0.5 * canonical_pred + 0.5 * (- swapped_pred)

    Parameters
    ----------
    predict_fn :
        Callable that maps a feature matrix → 1D ndarray of point-diff preds.
    df_inf :
        Non-augmented inference DataFrame.
    prepare_fn :
        Callable that maps a DataFrame → feature matrix accepted by predict_fn.

    Returns
    -------
    ndarray, shape (N,)
        Denoised point-differential predictions for the N original matchups.
    """
    N = len(df_inf)
    aug_df = _augment_with_swap(df_inf)

    X_aug = prepare_fn(aug_df)
    preds_all = predict_fn(X_aug)

    canonical_preds = preds_all[:N]
    swapped_preds = preds_all[N:]  # from B's perspective → negate
    return 0.5 * canonical_preds + 0.5 * (-swapped_preds)


# ---------------------------------------------------------------------------
# FNMLP helpers
# ---------------------------------------------------------------------------


def _fnmlp_extract(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix and point_diff arrays from a DataFrame."""
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_diff = df["point_diff"].to_numpy(dtype=np.float64)
    return X, y_diff


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Side-challenge 2026 inference: ensemble point-differential models."
    )
    parser.add_argument(
        "--n-mae-configs", type=int, default=40,
        help="Number of MAE residual-boosted HP configs (default: 40).",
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
    logger.info("Loading historical dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("Dataset shape: %d rows x %d columns", *df.shape)

    df = _add_point_diff(df)
    logger.info("After joining point_diff: %d rows", len(df))

    # ------------------------------------------------------------------
    # 2. Split data (ALL non-2020 seasons, including former holdout)
    # ------------------------------------------------------------------
    train, val = _split_train_val(df)
    trainval = pd.concat([train, val], ignore_index=True)

    # Augmented training sets (base + A/B-swapped with negated point_diff)
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)

    logger.info(
        "Splits — train: %d | val: %d | trainval: %d | "
        "train_aug: %d | trainval_aug: %d",
        len(train), len(val), len(trainval), len(train_aug), len(trainval_aug),
    )

    feature_cols = [c for c in _FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # Storage for denoised 2026 predictions per model
    model_2026_preds: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 3. Load 2026 inference dataset
    # ------------------------------------------------------------------
    inf_path = Path("data/stage2_inference_2026.parquet")
    logger.info("Loading 2026 inference dataset from %s", inf_path)
    df_inf = pd.read_parquet(inf_path)
    logger.info("Inference shape: %d rows x %d columns", *df_inf.shape)

    # Load sample submission for ID alignment
    df_sample = pd.read_csv(Path("data/SampleSubmissionStage2.csv"))
    logger.info("Sample submission: %d rows", len(df_sample))

    # ==================================================================
    # 4. MAE RESIDUAL BOOSTED POINT DIFF
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: mae_residual_boosted_pd (%d configs)", args.n_mae_configs)
    logger.info("=" * 60)
    mae_t0 = time.time()

    model_mae = MAEPointDiffModel(
        random_state=_SEED,
        n_search_iter=args.n_mae_configs,
    )
    model_mae.get_feature_cols(train)
    # Fit imputer on trainval so the imputer sees all available data
    model_mae.fit_imputer(trainval)

    X_train_aug_mae = model_mae.prepare_X(train_aug)
    y_train_aug_mae = train_aug["point_diff"].to_numpy(dtype=np.float64)
    X_val_mae = model_mae.prepare_X(val)
    y_val_mae = val["point_diff"].to_numpy(dtype=np.float64)

    # Phase 1: Tune on augmented train → non-augmented val
    logger.info("Tuning mae_residual_boosted_pd...")
    best_params_mae = model_mae.tune(X_train_aug_mae, y_train_aug_mae, X_val_mae, y_val_mae)
    logger.info("mae_residual_boosted_pd best params: %s", best_params_mae)

    # Phase 2: Retrain on full augmented trainval
    logger.info("Retraining mae_residual_boosted_pd on full augmented trainval...")
    X_trainval_aug_mae = model_mae.prepare_X(trainval_aug)
    y_trainval_aug_mae = trainval_aug["point_diff"].to_numpy(dtype=np.float64)
    model_mae.fit(X_trainval_aug_mae, y_trainval_aug_mae, params=best_params_mae)

    # In-sample sanity check
    X_trainval_mae = model_mae.prepare_X(trainval)
    y_trainval_mae = trainval["point_diff"].to_numpy(dtype=np.float64)
    insample_mae = _compute_pd_metrics(model_mae.predict(X_trainval_mae), y_trainval_mae)
    logger.info(
        "mae_residual_boosted_pd in-sample — MAE: %.4f  MSE: %.4f  Acc: %.4f",
        insample_mae["mae"], insample_mae["mse"], insample_mae["accuracy"],
    )

    # Phase 3: Augmented-average 2026 inference
    model_2026_preds["mae_residual_boosted_pd"] = _augmented_avg_pd_inference(
        model_mae.predict, df_inf, model_mae.prepare_X,
    )
    logger.info(
        "mae_residual_boosted_pd 2026 preds — mean: %.4f  std: %.4f  "
        "min: %.4f  max: %.4f  (%.1fs)",
        model_2026_preds["mae_residual_boosted_pd"].mean(),
        model_2026_preds["mae_residual_boosted_pd"].std(),
        model_2026_preds["mae_residual_boosted_pd"].min(),
        model_2026_preds["mae_residual_boosted_pd"].max(),
        time.time() - mae_t0,
    )

    # ==================================================================
    # 5. XGBOOST MAE POINT DIFF
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: xgb_mae_point_diff (%d configs)", args.n_xgb_configs)
    logger.info("=" * 60)
    xgb_t0 = time.time()

    model_xgb = XGBMAEPointDiffModel(
        random_state=_SEED,
        n_search_iter=args.n_xgb_configs,
    )
    model_xgb.get_feature_cols(train)

    X_train_aug_xgb = model_xgb.prepare_X(train_aug)
    y_train_aug_xgb = train_aug["point_diff"].to_numpy(dtype=np.float64)
    X_val_xgb = model_xgb.prepare_X(val)
    y_val_xgb = val["point_diff"].to_numpy(dtype=np.float64)

    # Phase 1: Tune on augmented train → non-augmented val
    logger.info("Tuning xgb_mae_point_diff...")
    best_params_xgb = model_xgb.tune(X_train_aug_xgb, y_train_aug_xgb, X_val_xgb, y_val_xgb)
    logger.info("xgb_mae_point_diff best params: %s", best_params_xgb)

    # Phase 2: Retrain on full augmented trainval
    logger.info("Retraining xgb_mae_point_diff on full augmented trainval...")
    X_trainval_aug_xgb = model_xgb.prepare_X(trainval_aug)
    y_trainval_aug_xgb = trainval_aug["point_diff"].to_numpy(dtype=np.float64)
    model_xgb.fit(X_trainval_aug_xgb, y_trainval_aug_xgb, params=best_params_xgb)

    # In-sample sanity check
    X_trainval_xgb = model_xgb.prepare_X(trainval)
    y_trainval_xgb = trainval["point_diff"].to_numpy(dtype=np.float64)
    insample_xgb = _compute_pd_metrics(model_xgb.predict(X_trainval_xgb), y_trainval_xgb)
    logger.info(
        "xgb_mae_point_diff in-sample — MAE: %.4f  MSE: %.4f  Acc: %.4f",
        insample_xgb["mae"], insample_xgb["mse"], insample_xgb["accuracy"],
    )

    # Phase 3: Augmented-average 2026 inference
    model_2026_preds["xgb_mae_point_diff"] = _augmented_avg_pd_inference(
        model_xgb.predict, df_inf, model_xgb.prepare_X,
    )
    logger.info(
        "xgb_mae_point_diff 2026 preds — mean: %.4f  std: %.4f  "
        "min: %.4f  max: %.4f  (%.1fs)",
        model_2026_preds["xgb_mae_point_diff"].mean(),
        model_2026_preds["xgb_mae_point_diff"].std(),
        model_2026_preds["xgb_mae_point_diff"].min(),
        model_2026_preds["xgb_mae_point_diff"].max(),
        time.time() - xgb_t0,
    )

    # ==================================================================
    # 6. FRANKEN-NORMAL MLP (point-diff via mu parameter)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Training: franken_normal_mlp (%d configs)", args.n_fnmlp_configs)
    logger.info("=" * 60)
    fnmlp_t0 = time.time()

    fnmlp_feature_cols = [c for c in _FEATURE_COLS if c in train.columns]

    # Extract raw arrays
    X_train_aug_raw_fn, y_train_aug_diff_fn = _fnmlp_extract(train_aug, fnmlp_feature_cols)
    X_val_raw_fn, y_val_diff_fn = _fnmlp_extract(val, fnmlp_feature_cols)
    y_val_wins_fn = val["target_a_wins"].to_numpy(dtype=np.float64)

    # Fit preprocessor on augmented train, transform val
    preproc_fn = FNMLPPreprocessor()
    X_train_aug_fn = preproc_fn.fit_transform(X_train_aug_raw_fn)
    X_val_fn = preproc_fn.transform(X_val_raw_fn)
    fnmlp_input_dim = preproc_fn.effective_input_dim

    # Sample HP configs from the full parameter grid
    rng_fn = np.random.RandomState(_SEED)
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

    # Phase 1: Tune — early stopping on val quantile loss, select by val Brier
    fnmlp_tune_results: list[tuple[dict, float, int]] = []
    for i, cfg in enumerate(fnmlp_configs, 1):
        logger.info("  FNMLP config %d/%d: %s", i, len(fnmlp_configs), cfg)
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
            X_train_aug_fn, y_train_aug_diff_fn,
            X_val_fn, y_val_diff_fn,
        )
        val_eval_fn = trainer_fn.evaluate(X_val_fn, y_val_diff_fn, y_val_wins_fn)
        val_brier_fn = val_eval_fn["brier"]
        best_epoch_fn = result_fn["best_epoch"]
        logger.info("    → val_brier=%.4f  best_epoch=%d", val_brier_fn, best_epoch_fn)
        fnmlp_tune_results.append((cfg, val_brier_fn, best_epoch_fn))

    selected_fnmlp, median_best_epoch_fn = _fnmlp_select_best_config(
        fnmlp_tune_results, top_k=5,
    )
    logger.info("Franken-Normal MLP selected config: %s", selected_fnmlp)
    logger.info("Franken-Normal MLP median best_epoch: %d", median_best_epoch_fn)

    # Phase 2: Retrain on full augmented trainval
    X_trainval_aug_raw_fn, y_trainval_aug_diff_fn = _fnmlp_extract(
        trainval_aug, fnmlp_feature_cols,
    )
    preproc_final_fn = FNMLPPreprocessor()
    X_trainval_aug_fn = preproc_final_fn.fit_transform(X_trainval_aug_raw_fn)
    fnmlp_input_dim_final = preproc_final_fn.effective_input_dim

    # Scale epoch count: same effective data volume as the tuning run
    n_retrain_epochs_fn = max(1, int(math.ceil(
        median_best_epoch_fn * len(train_aug) / max(len(trainval_aug), 1)
    )))
    logger.info(
        "Franken-Normal MLP retrain: %d epochs (scaled from %d, "
        "train_aug=%d → trainval_aug=%d)",
        n_retrain_epochs_fn, median_best_epoch_fn, len(train_aug), len(trainval_aug),
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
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

    # In-sample sanity check
    X_trainval_eval_raw_fn, y_trainval_diff_eval_fn = _fnmlp_extract(
        trainval, fnmlp_feature_cols,
    )
    X_trainval_eval_fn = preproc_final_fn.transform(X_trainval_eval_raw_fn)
    y_trainval_wins_fn = trainval["target_a_wins"].to_numpy(dtype=np.float64)
    insample_fnmlp_eval = trainer_fnmlp_final.evaluate(
        X_trainval_eval_fn, y_trainval_diff_eval_fn, y_trainval_wins_fn,
    )
    insample_fnmlp_preds = trainer_fnmlp_final.predict_params(X_trainval_eval_fn)["mu"]
    insample_fnmlp_pd = _compute_pd_metrics(insample_fnmlp_preds, y_trainval_diff_eval_fn)
    logger.info(
        "franken_normal_mlp in-sample — MAE: %.4f  MSE: %.4f  Acc: %.4f  "
        "Brier: %.4f",
        insample_fnmlp_pd["mae"], insample_fnmlp_pd["mse"],
        insample_fnmlp_pd["accuracy"], insample_fnmlp_eval["brier"],
    )

    # Phase 3: Augmented-average 2026 inference
    def _fnmlp_predict_mu(X: np.ndarray) -> np.ndarray:
        return trainer_fnmlp_final.predict_params(X)["mu"]

    def _fnmlp_prepare(df_in: pd.DataFrame) -> np.ndarray:
        cols = [c for c in fnmlp_feature_cols if c in df_in.columns]
        X_raw = df_in[cols].to_numpy(dtype=np.float64)
        return preproc_final_fn.transform(X_raw)

    model_2026_preds["franken_normal_mlp"] = _augmented_avg_pd_inference(
        _fnmlp_predict_mu, df_inf, _fnmlp_prepare,
    )
    logger.info(
        "franken_normal_mlp 2026 preds — mean: %.4f  std: %.4f  "
        "min: %.4f  max: %.4f  (%.1f min)",
        model_2026_preds["franken_normal_mlp"].mean(),
        model_2026_preds["franken_normal_mlp"].std(),
        model_2026_preds["franken_normal_mlp"].min(),
        model_2026_preds["franken_normal_mlp"].max(),
        (time.time() - fnmlp_t0) / 60,
    )

    # ==================================================================
    # 7. Ensemble and write submission
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Building ensemble and writing submission")
    logger.info("=" * 60)

    all_preds = np.stack(list(model_2026_preds.values()), axis=0)
    ensemble_preds = np.mean(all_preds, axis=0)

    logger.info(
        "Ensemble preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f",
        ensemble_preds.mean(), ensemble_preds.std(),
        ensemble_preds.min(), ensemble_preds.max(),
    )

    # Build ID column matching sample submission format
    inf_ids = (
        df_inf["Season"].astype(int).astype(str)
        + "_"
        + df_inf["TeamA"].astype(int).astype(str)
        + "_"
        + df_inf["TeamB"].astype(int).astype(str)
    )

    submission = pd.DataFrame({"ID": inf_ids, "Pred": ensemble_preds})

    # Verify alignment with sample submission
    assert len(submission) == len(df_sample), (
        f"Row count mismatch: {len(submission)} vs {len(df_sample)}"
    )

    sample_ids = set(df_sample["ID"].tolist())
    sub_ids = set(submission["ID"].tolist())
    missing = sample_ids - sub_ids
    extra = sub_ids - sample_ids
    assert not missing, f"Missing {len(missing)} IDs from sample submission"
    assert not extra, f"Extra {len(extra)} IDs not in sample submission"

    # Sort to match sample submission order
    submission = submission.set_index("ID").loc[df_sample["ID"]].reset_index()

    submission.to_csv(_OUTPUT_CSV, index=False)
    logger.info("Submission written to %s (%d rows)", _OUTPUT_CSV, len(submission))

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
        logger.exception("Side-challenge 2026 inference failed!")
        sys.exit(1)
