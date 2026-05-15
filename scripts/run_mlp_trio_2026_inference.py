"""2026 Kaggle submission: ensemble of 3 MLP models for win-probability prediction.

Trains Franken-Normal MLP, Unconstrained Quantile MLP, and MLP Fuzzy Classifier
on ALL historical tournament data (1985-2025, excluding 2020), using a 70/30
season-level train/val split for hyperparameter tuning.

Training protocol per model:
  - Tune on augmented train → non-augmented val with early stopping
  - Select optimal hyperparameters (median of top-5)
  - Retrain on augmented trainval (= all data) with scaled epoch count

Inference:
  - Load pre-built 2026 feature dataset (data/stage2_inference_2026.parquet)
  - Predict on canonical + A/B-swapped orderings; average base and 1-swapped
  - Equal-weighted ensemble of the 3 models' denoised predictions
  - Write kaggle_mlp_trio_2026_submission.csv

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \\
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \\
    scripts/run_mlp_trio_2026_inference.py \\
    [--n-fnmlp-configs 30] [--n-uqmlp-configs 30] [--n-fuzzy-configs 30]

Outputs:
    kaggle_mlp_trio_2026_submission.csv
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
# Imports: data utilities
# ---------------------------------------------------------------------------

from src.stage_2_models.benchmark_models import (  # noqa: E402
    _INCREASED_FEATURE_SET_COLS,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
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

_OUTPUT_CSV = Path("kaggle_mlp_trio_2026_submission.csv")
_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)
_SEED: int = 42
_PROB_FLOOR: float = 0.001
_PROB_CEIL: float = 0.999


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to add point_diff."""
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
    """Augment by appending A/B-swapped copies, negating point_diff if present."""
    swapped = _build_swapped_df(df)
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()
    return pd.concat([df, swapped], ignore_index=True)


def _split_train_val(
    df: pd.DataFrame,
    random_state: int = _SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split all non-2020 data into 70% train / 30% val by season.

    Includes ALL seasons 1985-2025 (including former holdout 2023-2025)
    so that the final models are trained on maximum available data.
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


def _inf_extract(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Extract feature matrix from inference DataFrame (no targets)."""
    cols = [c for c in feature_cols if c in df.columns]
    return df[cols].to_numpy(dtype=np.float64)


def _augmented_avg_proba_inference(
    wrapper: object,
    df_inf: pd.DataFrame,
    feature_cols: list[str],
    preproc: FeaturePreprocessor,
) -> np.ndarray:
    """Denoise win-probability predictions by averaging canonical + (1 - swapped).

    Parameters
    ----------
    wrapper : object
        Must have ``predict_proba(X) -> 1D array`` returning P(TeamA wins).
    df_inf : DataFrame
        Non-augmented inference data.
    feature_cols : list[str]
        Feature column names.
    preproc : FeaturePreprocessor
        Fitted preprocessor.

    Returns
    -------
    ndarray, shape (N,)
        Denoised P(TeamA wins) for the N original matchups.
    """
    aug_df = _augment_with_swap(df_inf)
    N = len(df_inf)
    X_raw = _inf_extract(aug_df, feature_cols)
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
        description="2026 Kaggle submission: MLP trio ensemble win-probability predictions.",
    )
    parser.add_argument(
        "--n-fnmlp-configs", type=int, default=30,
        help="Number of Franken-Normal MLP HP configs (default: 30).",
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
    # 1. Load historical dataset and add point_diff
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

    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)

    logger.info(
        "Splits — train: %d | val: %d | trainval: %d | "
        "train_aug: %d | trainval_aug: %d",
        len(train), len(val), len(trainval), len(train_aug), len(trainval_aug),
    )

    feature_cols = [c for c in _FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # ------------------------------------------------------------------
    # 3. Load 2026 inference dataset
    # ------------------------------------------------------------------
    inf_path = Path("data/stage2_inference_2026.parquet")
    logger.info("Loading 2026 inference dataset from %s", inf_path)
    df_inf = pd.read_parquet(inf_path)
    logger.info("Inference shape: %d rows x %d columns", *df_inf.shape)

    df_sample = pd.read_csv(Path("data/SampleSubmissionStage2.csv"))
    logger.info("Sample submission: %d rows", len(df_sample))

    # Storage for denoised 2026 win-probability predictions per model.
    model_2026_preds: dict[str, np.ndarray] = {}

    # ==================================================================
    # 4. FRANKEN-NORMAL MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: franken_normal_mlp (%d configs, top-5 median)",
        args.n_fnmlp_configs,
    )
    logger.info("=" * 60)

    fnmlp_t0 = time.time()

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

    # Phase 2: Retrain on augmented trainval.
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

    # Phase 3: Augmented-average 2026 inference.
    model_2026_preds["franken_normal_mlp"] = _augmented_avg_proba_inference(
        fnmlp_wrapper, df_inf, feature_cols, preproc_final_fn,
    )
    logger.info(
        "FNMLP 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f  (%.1f min)",
        model_2026_preds["franken_normal_mlp"].mean(),
        model_2026_preds["franken_normal_mlp"].std(),
        model_2026_preds["franken_normal_mlp"].min(),
        model_2026_preds["franken_normal_mlp"].max(),
        (time.time() - fnmlp_t0) / 60,
    )

    # ==================================================================
    # 5. UNCONSTRAINED QUANTILE MLP
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: unconstrained_quantile_mlp (%d configs, top-5 median)",
        args.n_uqmlp_configs,
    )
    logger.info("=" * 60)

    uqmlp_t0 = time.time()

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

    # Phase 2: Retrain on augmented trainval.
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

    # Phase 3: Augmented-average 2026 inference.
    model_2026_preds["unconstrained_quantile_mlp"] = _augmented_avg_proba_inference(
        uqmlp_wrapper, df_inf, feature_cols, preproc_final_uq,
    )
    logger.info(
        "UQMLP 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f  (%.1f min)",
        model_2026_preds["unconstrained_quantile_mlp"].mean(),
        model_2026_preds["unconstrained_quantile_mlp"].std(),
        model_2026_preds["unconstrained_quantile_mlp"].min(),
        model_2026_preds["unconstrained_quantile_mlp"].max(),
        (time.time() - uqmlp_t0) / 60,
    )

    # ==================================================================
    # 6. MLP FUZZY CLASSIFIER
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "Training: fuzzy_classifier_m2 (%d configs, top-5 median)",
        args.n_fuzzy_configs,
    )
    logger.info("=" * 60)

    fuzzy_t0 = time.time()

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

    # Phase 2: Retrain on augmented trainval.
    _, _, y_trainval_wins_fz = _mlp_extract(trainval_aug, feature_cols)
    preproc_final_fz = FeaturePreprocessor()
    X_trainval_fz = preproc_final_fz.fit_transform(X_trainval_raw_fn)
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

    # Phase 3: Augmented-average 2026 inference.
    model_2026_preds["fuzzy_classifier_m2"] = _augmented_avg_proba_inference(
        fuzzy_wrapper, df_inf, feature_cols, preproc_final_fz,
    )
    logger.info(
        "Fuzzy 2026 preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f  (%.1f min)",
        model_2026_preds["fuzzy_classifier_m2"].mean(),
        model_2026_preds["fuzzy_classifier_m2"].std(),
        model_2026_preds["fuzzy_classifier_m2"].min(),
        model_2026_preds["fuzzy_classifier_m2"].max(),
        (time.time() - fuzzy_t0) / 60,
    )

    # ==================================================================
    # 7. Ensemble and write submission
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Building ensemble and writing submission")
    logger.info("=" * 60)

    all_preds = np.stack(list(model_2026_preds.values()), axis=0)
    ensemble_preds = np.mean(all_preds, axis=0)

    # Clamp to avoid extreme Brier penalties.
    ensemble_preds = np.clip(ensemble_preds, _PROB_FLOOR, _PROB_CEIL)

    logger.info(
        "Ensemble preds — mean: %.4f  std: %.4f  min: %.4f  max: %.4f",
        ensemble_preds.mean(), ensemble_preds.std(),
        ensemble_preds.min(), ensemble_preds.max(),
    )

    # Per-model summary.
    for name, preds in model_2026_preds.items():
        logger.info(
            "  %s — mean: %.4f  std: %.4f", name, preds.mean(), preds.std(),
        )

    # Build ID column matching Kaggle submission format.
    inf_ids = (
        df_inf["Season"].astype(int).astype(str)
        + "_"
        + df_inf["TeamA"].astype(int).astype(str)
        + "_"
        + df_inf["TeamB"].astype(int).astype(str)
    )

    submission = pd.DataFrame({"ID": inf_ids, "Pred": ensemble_preds})

    # Verify alignment with sample submission.
    assert len(submission) == len(df_sample), (
        f"Row count mismatch: {len(submission)} vs {len(df_sample)}"
    )

    sample_ids = set(df_sample["ID"].tolist())
    sub_ids = set(submission["ID"].tolist())
    missing = sample_ids - sub_ids
    extra = sub_ids - sample_ids
    assert not missing, f"Missing {len(missing)} IDs from sample submission"
    assert not extra, f"Extra {len(extra)} IDs not in sample submission"

    # Sort to match sample submission order.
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
        logger.exception("MLP trio 2026 inference failed!")
        sys.exit(1)
