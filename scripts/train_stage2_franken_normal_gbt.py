"""Train the Franken-Normal quantile gradient boosted tree ensemble Stage 2 model.

Runs three phases:
  Phase 1: Parallel random search hyperparameter tuning on augmented train →
           non-augmented val with early stopping on composite quantile loss.
           Top-10 configs → median hyperparameters.
  Phase 2: Retrain median config on augmented train+val with fixed n_estimators
           (no early stopping).
  Phase 3: Evaluate on non-augmented train+val (in-sample) and non-augmented
           test (out-of-sample); generate analytics.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_franken_normal_gbt.py [--n-workers 4] [--n-configs 150]

Outputs:
    src/stage_2_models/analytics/  — evaluation report, calibration plots,
                                     brier_scores.txt
"""

from __future__ import annotations

import argparse
import itertools
import logging
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

from src.stage_2_models.benchmark_models import (  # noqa: E402
    AnalyticsGenerator,
    DataSplitter,
    _INCREASED_FEATURE_SET_COLS,
)
from src.stage_2_models.franken_normal_gbt.model import (  # noqa: E402
    FrankenNormalQuantileGBT,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)


# ---------------------------------------------------------------------------
# Feature column list
# ---------------------------------------------------------------------------

_GBT_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)


# ---------------------------------------------------------------------------
# Hyperparameter search space
# ---------------------------------------------------------------------------

_PARAM_GRID: dict[str, list] = {
    "n_estimators": [700],
    "max_depth": [3, 4, 5, 6],
    "min_samples_leaf": [10, 20, 30, 40, 50, 60],
    "learning_rate": [0.005, 0.01, 0.05, 0.1],
    "max_features_frac": [None, 0.3, 0.5],
}

_DEFAULT_N_CONFIGS: int = 150
_DEFAULT_N_WORKERS: int = 4
_TUNING_PATIENCE: int = 45

# Integer hyperparameters that need int cast after median
_INT_HP: set[str] = {"n_estimators", "max_depth", "min_samples_leaf"}

# MAE analytics header (matches format in train_stage2_mae_point_diff.py)
_MAE_ANALYTICS_HEADER: str = (
    f"{'Model':<25}{'Split':<14}{'# Regr':>8}"
    f"{'MAE':>12}{'MSE':>14}{'Accuracy':>12}\n"
    f"{'-' * 85}\n"
)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to get point differential.

    The parquet does not contain actual point differential — only model
    predictions and binary target_a_wins.  We derive it from the compact
    tournament results files.

    Parameters
    ----------
    df : DataFrame
        Stage 2 dataset with Season, DayNum, TeamA, TeamB columns.

    Returns
    -------
    DataFrame
        Input with an added ``point_diff`` column (TeamA score - TeamB score).
    """
    m_path = Path("data/MNCAATourneyCompactResults.csv")
    w_path = Path("data/WNCAATourneyCompactResults.csv")
    m_tourney = pd.read_csv(m_path)
    w_tourney = pd.read_csv(w_path)
    tourney = pd.concat([m_tourney, w_tourney], ignore_index=True)

    # Orient canonically: TeamA = min ID, TeamB = max ID
    tourney["TeamA"] = tourney[["WTeamID", "LTeamID"]].min(axis=1)
    tourney["TeamB"] = tourney[["WTeamID", "LTeamID"]].max(axis=1)
    tourney["point_diff"] = np.where(
        tourney["WTeamID"] == tourney["TeamA"],
        tourney["WScore"] - tourney["LScore"],   # A won → positive
        tourney["LScore"] - tourney["WScore"],   # A lost → negative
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
    """Augment a DataFrame by appending A/B-swapped copies of all rows.

    Uses the transformer dataset's ``_build_swapped_df`` for feature columns,
    and additionally negates the ``point_diff`` column (which is not part of
    the transformer's feature set but is needed here as a target).

    Parameters
    ----------
    df : DataFrame
        Must contain ``point_diff`` and ``target_a_wins`` columns.

    Returns
    -------
    DataFrame
        Concatenation of original + swapped rows (2x the input size).
    """
    swapped = _build_swapped_df(df)

    # _build_swapped_df flips target_a_wins but doesn't know about point_diff.
    # Negate it: if A scored +7, then from B's perspective it's -7.
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()

    return pd.concat([df, swapped], ignore_index=True)


def _prepare_arrays(
    df: pd.DataFrame, feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract X, y_point_diff, y_wins from a DataFrame.

    Parameters
    ----------
    df : DataFrame
        Must contain feature columns, ``point_diff``, and ``target_a_wins``.
    feature_cols : list[str]
        Columns to use as features.

    Returns
    -------
    X : ndarray, shape (N, D)
    y_point_diff : ndarray, shape (N,)
    y_wins : ndarray, shape (N,)
    """
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_point_diff = df["point_diff"].to_numpy(dtype=np.float64)
    y_wins = df["target_a_wins"].to_numpy(dtype=np.float64)
    return X, y_point_diff, y_wins


# ---------------------------------------------------------------------------
# Worker function for parallel hyperparameter tuning
# ---------------------------------------------------------------------------


def _eval_gbt_config(
    config: dict,
    X_train: np.ndarray,
    y_train_diff: np.ndarray,
    y_train_wins: np.ndarray,
    X_val: np.ndarray,
    y_val_diff: np.ndarray,
    y_val_wins: np.ndarray,
    n_original_rows: int,
    tuning_patience: int,
) -> tuple[dict, float, float, int]:
    """Train a single Franken-Normal quantile GBT config.

    Module-level function so it can be pickled by the ``fork`` multiprocessing
    context.

    Parameters
    ----------
    config : dict
        Hyperparameter dict for FrankenNormalQuantileGBT (excludes random_state
        and patience).
    X_train : ndarray
        Augmented training features.
    y_train_diff, y_train_wins : ndarray
        Augmented training targets.
    X_val : ndarray
        Non-augmented validation features.
    y_val_diff, y_val_wins : ndarray
        Non-augmented validation targets.
    n_original_rows : int
        Number of canonical (non-swapped) rows in X_train for game-level
        bootstrap.
    tuning_patience : int
        Early stopping patience.

    Returns
    -------
    tuple[dict, float, float, int]
        (config, val_quantile_loss, val_brier, best_n_estimators)
    """
    model = FrankenNormalQuantileGBT(
        **config,
        random_state=42,
        patience=tuning_patience,
    )
    model.fit(
        X_train, y_train_diff, y_train_wins,
        X_val=X_val, y_val_point_diff=y_val_diff, y_val_wins=y_val_wins,
        n_original_rows=n_original_rows,
    )

    # Evaluate on non-augmented validation data
    val_proba = model.predict_proba(X_val)
    val_brier = float(np.mean((val_proba[:, 3] - y_val_wins) ** 2))

    # Composite quantile loss on validation (this drives HP selection)
    val_preds = model.predict(X_val)
    val_qloss = model._evaluate_quantile_loss(val_preds, y_val_diff)

    best_n = model._best_n_estimators
    return config, val_qloss, val_brier, best_n


# ---------------------------------------------------------------------------
# Subprocess-based parallel tuning
# ---------------------------------------------------------------------------


def _tune_in_subprocess(
    configs: list[dict],
    X_train: np.ndarray,
    y_train_diff: np.ndarray,
    y_train_wins: np.ndarray,
    X_val: np.ndarray,
    y_val_diff: np.ndarray,
    y_val_wins: np.ndarray,
    n_original_rows: int,
    tuning_patience: int,
    n_workers: int,
) -> list[tuple[dict, float, float, int]]:
    """Run all Franken-Normal quantile GBT tuning in an isolated subprocess.

    Parameters
    ----------
    configs : list[dict]
        Hyperparameter configurations to evaluate.
    X_train, y_train_diff, y_train_wins : ndarray
        Augmented training data.
    X_val, y_val_diff, y_val_wins : ndarray
        Non-augmented validation data.
    n_original_rows : int
        Number of canonical rows in X_train.
    tuning_patience : int
        Early stopping patience.
    n_workers : int
        Number of parallel workers inside the subprocess.

    Returns
    -------
    list[tuple[dict, float, float, int]]
        List of (config, val_quantile_loss, val_brier, best_n_estimators).
    """
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f_in:
        pickle.dump(
            (configs, X_train, y_train_diff, y_train_wins,
             X_val, y_val_diff, y_val_wins,
             n_original_rows, tuning_patience, n_workers),
            f_in,
        )
        in_path = f_in.name

    out_path = in_path.replace(".pkl", "_out.pkl")

    project_root = str(Path(__file__).resolve().parent.parent)
    worker_code = f"""
import pickle, multiprocessing, sys, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("franken_normal_gbt_tune_worker")
sys.path.insert(0, {project_root!r})

from scripts.train_stage2_franken_normal_gbt import _eval_gbt_config

with open({in_path!r}, "rb") as f:
    (configs, X_train, y_train_diff, y_train_wins,
     X_val, y_val_diff, y_val_wins,
     n_original_rows, tuning_patience, n_workers) = pickle.load(f)

total = len(configs)
shared = (X_train, y_train_diff, y_train_wins,
          X_val, y_val_diff, y_val_wins,
          n_original_rows, tuning_patience)

logger.info("Starting Franken-Normal quantile GBT tuning: %d configs, %d workers", total, n_workers)

def _eval_and_log(item):
    cfg_idx, cfg = item
    result = _eval_gbt_config(cfg, *shared)
    logger.info("  Config %d/%d done — val_qloss=%.4f val_brier=%.4f n_est=%d",
                cfg_idx, total, result[1], result[2], result[3])
    return result

indexed_configs = list(enumerate(configs, 1))

if n_workers > 1:
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.map(_eval_and_log, indexed_configs)
else:
    results = [_eval_and_log(item) for item in indexed_configs]

best_qloss = min(r[1] for r in results)
best_brier = min(r[2] for r in results)
logger.info("Subprocess tuning done: %d configs, best val_qloss=%.4f, best val_brier=%.4f",
            len(results), best_qloss, best_brier)

with open({out_path!r}, "wb") as f:
    pickle.dump(results, f)
"""
    logger.info(
        "Launching tuning subprocess: %d configs, %d workers",
        len(configs), n_workers,
    )
    proc = subprocess.run(
        [sys.executable, "-c", worker_code],
        stdout=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Franken-Normal quantile GBT tuning subprocess failed (exit {proc.returncode})"
        )

    with open(out_path, "rb") as f:
        results: list[tuple[dict, float, float, int]] = pickle.load(f)

    Path(in_path).unlink(missing_ok=True)
    Path(out_path).unlink(missing_ok=True)

    best_qloss = min(r[1] for r in results)
    best_brier = min(r[2] for r in results)
    logger.info(
        "Tuning complete: %d configs evaluated, best val_qloss=%.4f, best val_brier=%.4f",
        len(results), best_qloss, best_brier,
    )
    return results


# ---------------------------------------------------------------------------
# Median hyperparameter selection from top-K configs
# ---------------------------------------------------------------------------


def _select_median_config(
    results: list[tuple[dict, float, float, int]],
    top_k: int = 10,
) -> dict:
    """Select median hyperparameters from the top-K configurations.

    Configs are ranked by val_quantile_loss (index 1 of each result tuple).

    Parameters
    ----------
    results : list[tuple[dict, float, float, int]]
        Each element is (config, val_quantile_loss, val_brier, best_n_estimators).
    top_k : int
        Number of top configs to use for median computation.

    Returns
    -------
    dict
        Median hyperparameters including ``n_estimators`` (from early
        stopping counts).
    """
    sorted_results = sorted(results, key=lambda r: r[1])
    top_k = min(top_k, len(sorted_results))
    top_results = sorted_results[:top_k]

    best_qloss = top_results[0][1]
    worst_top_qloss = top_results[-1][1]
    logger.info(
        "Top-%d val_qloss range: [%.4f, %.4f]",
        top_k, best_qloss, worst_top_qloss,
    )

    # Log individual top-K results
    for i, (cfg, qloss, brier, n_est) in enumerate(top_results, 1):
        logger.info(
            "  #%d: val_qloss=%.4f val_brier=%.4f n_est=%d %s",
            i, qloss, brier, n_est, cfg,
        )

    # Compute median of each hyperparameter
    all_hp_names = list(top_results[0][0].keys())
    median_params: dict = {}

    for hp in all_hp_names:
        values = [r[0][hp] for r in top_results]

        # Handle max_features_frac which can be None
        if hp == "max_features_frac":
            none_count = sum(1 for v in values if v is None)
            if none_count > len(values) / 2:
                median_params[hp] = None
            else:
                non_none = [v for v in values if v is not None]
                median_params[hp] = float(np.median(non_none))
            continue

        med = float(np.median(values))
        median_params[hp] = int(round(med)) if hp in _INT_HP else med

    # Median n_estimators from early-stopping counts
    n_est_values = [r[3] for r in top_results]
    median_n_estimators = int(round(float(np.median(n_est_values))))
    median_params["n_estimators"] = median_n_estimators

    logger.info("Median-of-top-%d config: %s", top_k, median_params)
    return median_params


# ---------------------------------------------------------------------------
# Analytics wrapper
# ---------------------------------------------------------------------------


class _FrankenNormalQuantileGBTWrapper:
    """Adapts FrankenNormalQuantileGBT for AnalyticsGenerator compatibility.

    AnalyticsGenerator expects ``predict_proba(X) -> 1D array of P(A wins)``.
    This wrapper extracts the Franken-Normal CDF implied win probability
    (column 3 of predict_proba output).

    Parameters
    ----------
    model : FrankenNormalQuantileGBT
        Fitted ensemble.
    """

    def __init__(self, model: FrankenNormalQuantileGBT) -> None:
        self._model = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of P(team A wins)."""
        proba = self._model.predict_proba(X)
        return proba[:, 3]

    def brier_score(self, X: np.ndarray, y: np.ndarray) -> float:
        p = self.predict_proba(X)
        return float(np.mean((p - y) ** 2))

    def log_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(self.predict_proba(X), 1e-15, 1.0 - 1e-15)
        return -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def accuracy_rate(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = (self.predict_proba(X) > 0.5).astype(int)
        return float(np.mean(preds == y))


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 Franken-Normal quantile GBT with parallel HP tuning."
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=_DEFAULT_N_WORKERS,
        help=f"Number of parallel worker processes for tuning (default: {_DEFAULT_N_WORKERS}). "
        "Set to 1 for sequential tuning.",
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=_DEFAULT_N_CONFIGS,
        help=f"Number of random hyperparameter configurations to evaluate "
        f"(default: {_DEFAULT_N_CONFIGS}).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()

    logger.info(
        "Settings: n_workers=%d, n_configs=%d", args.n_workers, args.n_configs
    )

    # ------------------------------------------------------------------
    # 1. Load and prepare data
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
    splitter = DataSplitter()
    train, val, test = splitter.split(df)
    trainval = pd.concat([train, val], ignore_index=True)
    logger.info(
        "Splits — train: %d | val: %d | test: %d | train+val: %d",
        len(train), len(val), len(test), len(trainval),
    )

    feature_cols = [c for c in _GBT_FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # Augment train (and trainval for Phase 2) with A/B swaps to enforce
    # antisymmetry during training.  Val and test are NOT augmented.
    train_aug = _augment_with_swap(train)
    trainval_aug = _augment_with_swap(trainval)
    logger.info(
        "After augmentation — train: %d->%d | train+val: %d->%d",
        len(train), len(train_aug),
        len(trainval), len(trainval_aug),
    )

    X_train, y_train_diff, y_train_wins = _prepare_arrays(train_aug, feature_cols)
    X_val, y_val_diff, y_val_wins = _prepare_arrays(val, feature_cols)
    X_test, y_test_diff, y_test_wins = _prepare_arrays(test, feature_cols)

    analytics_dir = Path("src/stage_2_models/analytics")
    analytics_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous franken_normal_quantile_gbt entries from brier_scores.txt
    brier_path = analytics_dir / "brier_scores.txt"
    if brier_path.exists():
        lines = brier_path.read_text().splitlines(keepends=True)
        lines = [ln for ln in lines if not ln.startswith("franken_normal_quantile_gbt")]
        brier_path.write_text("".join(lines))

    # ==================================================================
    # PHASE 1: Hyperparameter tuning via parallel random search
    # ==================================================================
    logger.info("=" * 60)
    logger.info(
        "PHASE 1: Hyperparameter tuning (%d configs, %d workers)",
        args.n_configs, args.n_workers,
    )
    logger.info("=" * 60)

    # Sample random configs from the full grid
    rng = np.random.RandomState(42)
    all_keys = list(_PARAM_GRID.keys())
    all_values = list(_PARAM_GRID.values())
    full_grid = list(itertools.product(*all_values))
    sample_idx = rng.choice(
        len(full_grid),
        size=min(args.n_configs, len(full_grid)),
        replace=False,
    )
    sampled_configs = [dict(zip(all_keys, full_grid[i])) for i in sample_idx]
    logger.info(
        "Sampled %d configs from grid of %d total",
        len(sampled_configs), len(full_grid),
    )

    # Run parallel tuning in subprocess
    results = _tune_in_subprocess(
        sampled_configs,
        X_train, y_train_diff, y_train_wins,
        X_val, y_val_diff, y_val_wins,
        n_original_rows=len(train),
        tuning_patience=_TUNING_PATIENCE,
        n_workers=args.n_workers,
    )

    # Select median config from top-10 (ranked by val_quantile_loss)
    median_config = _select_median_config(results, top_k=10)
    median_n_estimators = median_config.pop("n_estimators")

    phase1_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Phase 1 complete (%.1fs / %.1f min)", phase1_elapsed, phase1_elapsed / 60)
    logger.info("Median config: %s", median_config)
    logger.info("Median n_estimators: %d", median_n_estimators)

    # ==================================================================
    # PHASE 2: Retrain on augmented train+val with fixed n_estimators
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Retrain on train+val (n_estimators=%d)", median_n_estimators)
    logger.info("=" * 60)

    X_trainval, y_trainval_diff, y_trainval_wins = _prepare_arrays(
        trainval_aug, feature_cols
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

    phase2_elapsed = time.time() - start - phase1_elapsed
    logger.info("Phase 2 complete (%.1fs)", phase2_elapsed)

    # ==================================================================
    # PHASE 3: Evaluate and generate analytics
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 3: Evaluation and analytics")
    logger.info("=" * 60)

    # Evaluate on non-augmented data so Brier scores are comparable
    X_trainval_eval, y_trainval_diff_eval, y_trainval_wins_eval = _prepare_arrays(trainval, feature_cols)

    wrapper = _FrankenNormalQuantileGBTWrapper(model_final)
    model_name = "franken_normal_quantile_gbt"

    in_brier = wrapper.brier_score(X_trainval_eval, y_trainval_wins_eval)
    in_acc = wrapper.accuracy_rate(X_trainval_eval, y_trainval_wins_eval)
    in_ll = wrapper.log_loss(X_trainval_eval, y_trainval_wins_eval)

    test_brier = wrapper.brier_score(X_test, y_test_wins)
    test_acc = wrapper.accuracy_rate(X_test, y_test_wins)
    test_ll = wrapper.log_loss(X_test, y_test_wins)

    logger.info(
        "%s — In-sample: Brier=%.4f Acc=%.4f LL=%.4f | "
        "Test: Brier=%.4f Acc=%.4f LL=%.4f",
        model_name, in_brier, in_acc, in_ll,
        test_brier, test_acc, test_ll,
    )

    # Write Brier scores
    with brier_path.open("a") as f:
        f.write(
            f"{model_name:<35}{'in_sample':<12}{len(feature_cols):>8}"
            f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
        )
        f.write(
            f"{model_name:<35}{'test':<12}{len(feature_cols):>8}"
            f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
        )

    # Generate calibration and accuracy-by-prob plots
    generator = AnalyticsGenerator(output_dir=analytics_dir)

    generator._save_calibration_plot(
        wrapper, model_name, X_trainval_eval, y_trainval_wins_eval, "in_sample",
    )
    generator._save_calibration_plot(
        wrapper, model_name, X_test, y_test_wins, "test",
    )
    generator._save_accuracy_by_prob_plot(
        wrapper, model_name, X_trainval_eval, y_trainval_wins_eval, "in_sample",
    )
    generator._save_accuracy_by_prob_plot(
        wrapper, model_name, X_test, y_test_wins, "test",
    )

    # ------------------------------------------------------------------
    # MAE analytics (point-differential side-challenge)
    # ------------------------------------------------------------------
    mae_analytics_dir = Path("src/stage_2_models/mae_analytics")
    mae_analytics_dir.mkdir(parents=True, exist_ok=True)
    mae_analytics_path = mae_analytics_dir / "analytics.txt"

    # Clear previous franken_normal_quantile_gbt entries
    if mae_analytics_path.exists():
        mae_lines = mae_analytics_path.read_text().splitlines(keepends=True)
        mae_lines = [ln for ln in mae_lines if not ln.startswith("franken_normal_quantile_gbt")]
        mae_analytics_path.write_text("".join(mae_lines))

    # Ensure header exists
    if not mae_analytics_path.exists() or mae_analytics_path.stat().st_size == 0:
        mae_analytics_path.write_text(_MAE_ANALYTICS_HEADER)

    # mu is the median of the Franken-Normal → MAE-optimal prediction
    mu_in = model_final.predict(X_trainval_eval)[:, 0]
    mu_test = model_final.predict(X_test)[:, 0]

    in_pt_mae = float(np.mean(np.abs(mu_in - y_trainval_diff_eval)))
    in_pt_mse = float(np.mean((mu_in - y_trainval_diff_eval) ** 2))
    nonzero_in = y_trainval_diff_eval != 0
    in_pt_acc = (
        float(np.mean(np.sign(mu_in[nonzero_in]) == np.sign(y_trainval_diff_eval[nonzero_in])))
        if np.any(nonzero_in) else 0.0
    )

    test_pt_mae = float(np.mean(np.abs(mu_test - y_test_diff)))
    test_pt_mse = float(np.mean((mu_test - y_test_diff) ** 2))
    nonzero_test = y_test_diff != 0
    test_pt_acc = (
        float(np.mean(np.sign(mu_test[nonzero_test]) == np.sign(y_test_diff[nonzero_test])))
        if np.any(nonzero_test) else 0.0
    )

    with mae_analytics_path.open("a") as f:
        f.write(
            f"{model_name:<25}{'in_sample':<14}{len(feature_cols):>8}"
            f"{in_pt_mae:>12.4f}{in_pt_mse:>14.4f}{in_pt_acc:>12.4f}\n"
        )
        f.write(
            f"{model_name:<25}{'test':<14}{len(feature_cols):>8}"
            f"{test_pt_mae:>12.4f}{test_pt_mse:>14.4f}{test_pt_acc:>12.4f}\n"
        )

    logger.info(
        "%s MAE analytics — In-sample: MAE=%.4f MSE=%.4f Acc=%.4f | "
        "Test: MAE=%.4f MSE=%.4f Acc=%.4f",
        model_name, in_pt_mae, in_pt_mse, in_pt_acc,
        test_pt_mae, test_pt_mse, test_pt_acc,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Median config: %s", median_config)
    logger.info("Median n_estimators: %d", median_n_estimators)
    logger.info("All analytics saved to %s", analytics_dir)
    logger.info(
        "Total runtime: %.1f seconds (%.1f minutes)",
        total_elapsed, total_elapsed / 60,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Franken-Normal quantile GBT training failed!")
        sys.exit(1)
