"""Train the Fuzzy Classifier MLP Stage 2 model.

Runs three phases:
  Phase 1: Sequential random-search hyperparameter tuning on augmented train ->
           non-augmented val with early stopping.  Select best config by val
           Brier score; take median of top-5 continuous HPs.
  Phase 2: Retrain best config on augmented train+val with scaled epoch count.
  Phase 3: Evaluate all 4 probability methods on non-augmented train+val
           (in-sample) and test (out-of-sample); generate analytics.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_mlp_fuzzy_classifier.py [--n-configs 30]

Outputs:
    src/stage_2_models/analytics/  -- brier_scores.txt, calibration plots
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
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
    AnalyticsGenerator,
    DataSplitter,
    _INCREASED_FEATURE_SET_COLS,
)
from src.stage_2_models.franken_normal_mlp.training import (  # noqa: E402
    FeaturePreprocessor,
)
from src.stage_2_models.mlp_fuzzy_classifier.model import FuzzyClassifierMLP  # noqa: E402
from src.stage_2_models.mlp_fuzzy_classifier.training import (  # noqa: E402
    FuzzyClassifierTrainer,
)
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    _build_swapped_df,
)


# ---------------------------------------------------------------------------
# Feature columns
# ---------------------------------------------------------------------------

_FEATURE_COLS: list[str] = list(_INCREASED_FEATURE_SET_COLS)


# ---------------------------------------------------------------------------
# Hyperparameter search space
# ---------------------------------------------------------------------------

_PARAM_GRID: dict[str, list] = {
    "lr": [5e-4, 1e-3, 2e-3],
    "l1_lambda": [0.0, 0.0005, 0.001, 0.002],
    "l2_lambda": [0.0005, 0.001, 0.002],
    "hidden_dims": [(64, 32, 16), (128, 64, 32), (64, 32)],
    "dropout": [0.1, 0.15, 0.2, 0.25],
    "penalty_weight": [0.0, 0.5, 1.0, 2.0],
}

_DEFAULT_N_CONFIGS: int = 30
_TUNING_MAX_EPOCHS: int = 300
_TUNING_PATIENCE: int = 25
_SEED: int = 42

# Continuous hyperparameters eligible for median aggregation
_CONTINUOUS_HPS: set[str] = {"lr", "l1_lambda", "l2_lambda", "dropout", "penalty_weight"}


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to get point differential.

    Needed for data augmentation (``_augment_with_swap`` negates point_diff).
    """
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
    """Augment by appending A/B-swapped copies of all rows."""
    swapped = _build_swapped_df(df)
    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"].to_numpy()
    return pd.concat([df, swapped], ignore_index=True)


def _extract_arrays(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix and win indicator from DataFrame.

    Returns
    -------
    X : ndarray, shape (N, D)
    y_wins : ndarray, shape (N,)
    """
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float64)
    y_wins = df["target_a_wins"].to_numpy(dtype=np.float64)
    return X, y_wins


# ---------------------------------------------------------------------------
# Analytics wrapper
# ---------------------------------------------------------------------------


class _FuzzyClassifierWrapper:
    """Adapts FuzzyClassifierTrainer for AnalyticsGenerator compatibility."""

    def __init__(self, trainer: FuzzyClassifierTrainer, method: int = 1) -> None:
        self._trainer = trainer
        self._method = method

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._trainer.predict_proba(X, method=self._method)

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
# Hyperparameter selection
# ---------------------------------------------------------------------------


def _select_best_config(
    results: list[tuple[dict, float, int]],
    top_k: int = 5,
) -> tuple[dict, int]:
    """Select best config from tuning results.

    For continuous HPs, takes median of top-K.  For categorical HPs
    (hidden_dims), takes the value from the single best config.
    Epoch count is the median of top-K best_epoch values.
    """
    sorted_results = sorted(results, key=lambda r: r[1])
    top_k = min(top_k, len(sorted_results))
    top_results = sorted_results[:top_k]

    logger.info(
        "Top-%d val Brier range: [%.4f, %.4f]",
        top_k, top_results[0][1], top_results[-1][1],
    )
    for i, (cfg, brier, n_ep) in enumerate(top_results, 1):
        logger.info("  #%d: val_brier=%.4f best_epoch=%d %s", i, brier, n_ep, cfg)

    best_cfg = top_results[0][0]

    selected: dict = {}
    for hp in best_cfg:
        if hp in _CONTINUOUS_HPS:
            values = [r[0][hp] for r in top_results]
            selected[hp] = float(np.median(values))
        else:
            selected[hp] = best_cfg[hp]

    epoch_values = [r[2] for r in top_results]
    median_epoch = int(round(float(np.median(epoch_values))))

    logger.info("Selected config (median of top-%d): %s", top_k, selected)
    logger.info("Median best_epoch: %d", median_epoch)
    return selected, median_epoch


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 Fuzzy Classifier MLP with hyperparameter tuning."
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=_DEFAULT_N_CONFIGS,
        help=f"Number of random HP configs to evaluate (default: {_DEFAULT_N_CONFIGS}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (default: cpu).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    start = time.time()
    device = torch.device(args.device)

    logger.info("Settings: n_configs=%d, device=%s", args.n_configs, device)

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

    feature_cols = [c for c in _FEATURE_COLS if c in train.columns]
    logger.info("Using %d feature columns", len(feature_cols))

    # Augment train with A/B swaps
    train_aug = _augment_with_swap(train)
    logger.info("Train augmented: %d -> %d rows", len(train), len(train_aug))

    # Extract arrays
    X_train_raw, y_train_wins = _extract_arrays(train_aug, feature_cols)
    X_val_raw, y_val_wins = _extract_arrays(val, feature_cols)
    X_test_raw, y_test_wins = _extract_arrays(test, feature_cols)

    # Preprocess: impute NaN + z-score standardise (fit on augmented train)
    preprocessor = FeaturePreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    input_dim = preprocessor.effective_input_dim

    analytics_dir = Path("src/stage_2_models/analytics")
    analytics_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous fuzzy entries from brier_scores.txt
    brier_path = analytics_dir / "brier_scores.txt"
    if brier_path.exists():
        lines = brier_path.read_text().splitlines(keepends=True)
        lines = [ln for ln in lines if not ln.startswith("fuzzy")]
        brier_path.write_text("".join(lines))

    # ==================================================================
    # PHASE 1: Hyperparameter tuning
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning (%d configs)", args.n_configs)
    logger.info("=" * 60)

    # Sample random configs
    rng = np.random.RandomState(_SEED)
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

    results: list[tuple[dict, float, int]] = []

    for i, config in enumerate(sampled_configs, 1):
        logger.info(
            "Config %d/%d: %s", i, len(sampled_configs), config,
        )
        torch.manual_seed(_SEED)
        np.random.seed(_SEED)

        model = FuzzyClassifierMLP(
            input_dim=input_dim,
            hidden_dims=config["hidden_dims"],
            dropout=config["dropout"],
        )
        trainer = FuzzyClassifierTrainer(
            model=model,
            device=device,
            l1_lambda=config["l1_lambda"],
            l2_lambda=config["l2_lambda"],
            lr=config["lr"],
            max_epochs=_TUNING_MAX_EPOCHS,
            patience=_TUNING_PATIENCE,
            penalty_weight=config["penalty_weight"],
        )
        result = trainer.train_with_early_stopping(
            X_train, y_train_wins, X_val, y_val_wins,
        )

        val_eval = trainer.evaluate(X_val, y_val_wins)
        val_brier = val_eval["brier"]
        best_epoch = result["best_epoch"]

        logger.info(
            "  -> val_brier=%.4f  best_epoch=%d",
            val_brier, best_epoch,
        )
        results.append((config, val_brier, best_epoch))

    # Select best config
    selected_config, median_best_epoch = _select_best_config(results, top_k=5)

    phase1_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(
        "Phase 1 complete (%.1fs / %.1f min)",
        phase1_elapsed, phase1_elapsed / 60,
    )

    # ==================================================================
    # PHASE 2: Retrain on augmented train+val
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Retrain on train+val")
    logger.info("=" * 60)

    # Augment combined train+val
    trainval_aug = _augment_with_swap(trainval)
    logger.info("Train+val augmented: %d -> %d rows", len(trainval), len(trainval_aug))

    X_trainval_raw, y_trainval_wins = _extract_arrays(trainval_aug, feature_cols)

    # Refit preprocessor on augmented train+val
    preprocessor_final = FeaturePreprocessor()
    X_trainval = preprocessor_final.fit_transform(X_trainval_raw)
    input_dim_final = preprocessor_final.effective_input_dim

    # Also transform non-augmented datasets for evaluation
    X_trainval_eval_raw, y_trainval_eval_wins = _extract_arrays(trainval, feature_cols)
    X_trainval_eval = preprocessor_final.transform(X_trainval_eval_raw)
    X_test_final = preprocessor_final.transform(X_test_raw)

    # Scale epochs DOWN: more rows per epoch in trainval -> fewer epochs needed.
    n_retrain_epochs = int(math.ceil(
        median_best_epoch * len(train_aug) / max(len(trainval_aug), 1)
    ))
    n_retrain_epochs = max(n_retrain_epochs, 1)
    logger.info(
        "Retrain epochs: %d (scaled from best_epoch=%d, data ratio=%.2f)",
        n_retrain_epochs, median_best_epoch,
        len(train_aug) / max(len(trainval_aug), 1),
    )

    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    model_final = FuzzyClassifierMLP(
        input_dim=input_dim_final,
        hidden_dims=selected_config["hidden_dims"],
        dropout=selected_config["dropout"],
    )
    trainer_final = FuzzyClassifierTrainer(
        model=model_final,
        device=device,
        l1_lambda=selected_config["l1_lambda"],
        l2_lambda=selected_config["l2_lambda"],
        lr=selected_config["lr"],
        max_epochs=n_retrain_epochs,
        penalty_weight=selected_config["penalty_weight"],
    )
    retrain_result = trainer_final.retrain(X_trainval, y_trainval_wins, n_retrain_epochs)

    if retrain_result["diverged"]:
        logger.warning("Retrain diverged — results may be unreliable")

    phase2_elapsed = time.time() - start - phase1_elapsed
    logger.info("Phase 2 complete (%.1fs)", phase2_elapsed)

    # ==================================================================
    # PHASE 3: Evaluate and generate analytics
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 3: Evaluation and analytics")
    logger.info("=" * 60)

    method_names = {1: "fuzzy_m1", 2: "fuzzy_m2", 3: "fuzzy_m3", 4: "fuzzy_m4"}

    for method_id, model_name in method_names.items():
        wrapper = _FuzzyClassifierWrapper(trainer_final, method=method_id)

        # In-sample (non-augmented train+val)
        in_brier = wrapper.brier_score(X_trainval_eval, y_trainval_eval_wins)
        in_acc = wrapper.accuracy_rate(X_trainval_eval, y_trainval_eval_wins)
        in_ll = wrapper.log_loss(X_trainval_eval, y_trainval_eval_wins)

        # Out-of-sample (test)
        test_brier = wrapper.brier_score(X_test_final, y_test_wins)
        test_acc = wrapper.accuracy_rate(X_test_final, y_test_wins)
        test_ll = wrapper.log_loss(X_test_final, y_test_wins)

        logger.info(
            "%s — In-sample: Brier=%.4f Acc=%.4f LL=%.4f | "
            "Test: Brier=%.4f Acc=%.4f LL=%.4f",
            model_name, in_brier, in_acc, in_ll,
            test_brier, test_acc, test_ll,
        )

        # Write Brier scores
        with brier_path.open("a") as f:
            f.write(
                f"{model_name:<35}{'in_sample':<12}{input_dim_final:>8}"
                f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
            )
            f.write(
                f"{model_name:<35}{'test':<12}{input_dim_final:>8}"
                f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
            )

    # Generate calibration and accuracy-by-prob plots (method 1 only)
    generator = AnalyticsGenerator(output_dir=analytics_dir)
    wrapper_m1 = _FuzzyClassifierWrapper(trainer_final, method=1)
    for split_name, X_split, y_split in [
        ("in_sample", X_trainval_eval, y_trainval_eval_wins),
        ("test", X_test_final, y_test_wins),
    ]:
        generator._save_calibration_plot(
            wrapper_m1, "fuzzy_m1", X_split, y_split, split_name,
        )
        generator._save_accuracy_by_prob_plot(
            wrapper_m1, "fuzzy_m1", X_split, y_split, split_name,
        )

    # ------------------------------------------------------------------
    # Raw output diagnostics
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Raw output diagnostics (test set)")
    logger.info("=" * 60)

    raw_test = trainer_final.predict_raw(X_test_final)
    p_a = raw_test["p_a_wins"]
    p_a_not = raw_test["p_a_not_wins"]
    p_b = raw_test["p_b_wins"]
    p_b_not = raw_test["p_b_not_wins"]

    # Check internal consistency
    sum_a = p_a + p_a_not
    sum_b = p_b + p_b_not
    sum_ab = p_a + p_b

    logger.info("P(A wins) + P(A not wins):  mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
                sum_a.mean(), sum_a.std(), sum_a.min(), sum_a.max())
    logger.info("P(B wins) + P(B not wins):  mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
                sum_b.mean(), sum_b.std(), sum_b.min(), sum_b.max())
    logger.info("P(A wins) + P(B wins):      mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
                sum_ab.mean(), sum_ab.std(), sum_ab.min(), sum_ab.max())

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Selected config: %s", selected_config)
    logger.info("Retrain epochs: %d (from median best_epoch=%d)", n_retrain_epochs, median_best_epoch)
    for method_id, model_name in method_names.items():
        wrapper = _FuzzyClassifierWrapper(trainer_final, method=method_id)
        test_brier = wrapper.brier_score(X_test_final, y_test_wins)
        logger.info("  %s test Brier: %.4f", model_name, test_brier)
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
        logger.exception("Fuzzy Classifier MLP training failed!")
        import sys
        sys.exit(1)
