"""Train the Franken-Normal Tabular Transformer Stage 2 model.

Runs three phases:
  Phase 1: Sequential random-search hyperparameter tuning on augmented train →
           non-augmented val with early stopping.  Select best config by val
           quantile loss; take median of top-5 continuous HPs.
  Phase 2: Retrain best config on augmented train+val with scaled epoch count.
  Phase 3: Evaluate on non-augmented train+val (in-sample) and test
           (out-of-sample); generate analytics.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_franken_normal_transformer.py [--n-configs 30]

Outputs:
    src/stage_2_models/analytics/  — brier_scores.txt, calibration plots
    src/stage_2_models/mae_analytics/ — MAE analytics
"""

from __future__ import annotations

import argparse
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
)
from src.stage_2_models.franken_normal_transformer.dataset import (  # noqa: E402
    FeaturePreprocessor,
    FrankenTransformerDataset,
)
from src.stage_2_models.franken_normal_transformer.model import (  # noqa: E402
    FrankenNormalTransformer,
)
from src.stage_2_models.franken_normal_transformer.training import (  # noqa: E402
    FrankenNormalTransformerTrainer,
    _EMBEDDING_DIM_TO_HEADS,
    tune_hyperparameters,
)


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def _add_point_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Join stage2 dataset with raw tournament results to get point differential.

    Parameters
    ----------
    df : DataFrame
        Stage 2 dataset with Season, DayNum, TeamA, TeamB columns.

    Returns
    -------
    DataFrame with an added ``point_diff`` column (TeamA score - TeamB score).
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
        logger.warning(
            "%d rows could not be matched to tournament results", n_missing,
        )
        df = df.dropna(subset=["point_diff"]).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Analytics wrapper
# ---------------------------------------------------------------------------


class _FrankenTransformerWrapper:
    """Adapts FrankenNormalTransformerTrainer for AnalyticsGenerator."""

    def __init__(
        self,
        trainer: FrankenNormalTransformerTrainer,
        preprocessor: FeaturePreprocessor,
    ) -> None:
        self._trainer = trainer
        self._preprocessor = preprocessor

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Not used directly — analytics use dataset-level methods."""
        raise NotImplementedError(
            "Use predict_proba_dataset instead"
        )

    def brier_score_dataset(
        self, dataset: FrankenTransformerDataset,
    ) -> float:
        result = self._trainer.evaluate(dataset)
        return result["brier"]

    def evaluate_dataset(
        self, dataset: FrankenTransformerDataset,
    ) -> dict:
        return self._trainer.evaluate(dataset)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 Franken-Normal Transformer.",
    )
    parser.add_argument(
        "--n-configs",
        type=int,
        default=30,
        help="Number of random HP configs to evaluate (default: 30).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size (default: 128).",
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
        "Settings: n_configs=%d, device=%s, batch_size=%d",
        args.n_configs, device, args.batch_size,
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

    analytics_dir = Path("src/stage_2_models/analytics")
    analytics_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous franken_normal_transformer entries from brier_scores.txt.
    brier_path = analytics_dir / "brier_scores.txt"
    model_name = "franken_normal_transformer"
    if brier_path.exists():
        lines = brier_path.read_text().splitlines(keepends=True)
        lines = [ln for ln in lines if not ln.startswith(model_name)]
        brier_path.write_text("".join(lines))

    # ==================================================================
    # PHASE 1: Hyperparameter tuning
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning (%d configs)", args.n_configs)
    logger.info("=" * 60)

    best_config, best_val_qloss, median_best_epoch, all_results = (
        tune_hyperparameters(
            train_df=train,
            val_df=val,
            device=device,
            n_configs=args.n_configs,
            batch_size=args.batch_size,
        )
    )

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

    # Fit preprocessor on combined train+val.
    preprocessor_final = FeaturePreprocessor()
    preprocessor_final.fit(trainval)

    # Build augmented train+val dataset.
    trainval_ds = FrankenTransformerDataset(
        trainval, preprocessor_final, augment=True,
    )

    # Build non-augmented datasets for evaluation.
    trainval_eval_ds = FrankenTransformerDataset(
        trainval, preprocessor_final, augment=False,
    )
    test_ds = FrankenTransformerDataset(
        test, preprocessor_final, augment=False,
    )

    # Scale epochs: more data per epoch → fewer epochs needed.
    train_aug_size = len(train) * 2
    trainval_aug_size = len(trainval) * 2
    n_retrain_epochs = int(math.ceil(
        median_best_epoch * train_aug_size / max(trainval_aug_size, 1)
    ))
    n_retrain_epochs = max(n_retrain_epochs, 1)
    logger.info(
        "Retrain epochs: %d (scaled from best_epoch=%d, ratio=%.2f)",
        n_retrain_epochs, median_best_epoch,
        train_aug_size / max(trainval_aug_size, 1),
    )

    torch.manual_seed(42)
    np.random.seed(42)

    emb_dim = best_config["embedding_dim"]
    n_heads = _EMBEDDING_DIM_TO_HEADS.get(emb_dim, 2)
    model_final = FrankenNormalTransformer(
        embedding_dim=emb_dim,
        n_heads=n_heads,
        dropout=best_config["dropout"],
        drop_key=best_config["drop_key"],
    )
    trainer_final = FrankenNormalTransformerTrainer(
        model=model_final,
        device=device,
        l1_lambda=best_config["l1_lambda"],
        l2_lambda=best_config["l2_lambda"],
        lambda_curv=best_config["lambda_curv"],
        lr=best_config["lr"],
        batch_size=args.batch_size,
        max_epochs=n_retrain_epochs,
    )
    retrain_result = trainer_final.retrain(trainval_ds, n_retrain_epochs)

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

    # In-sample evaluation (non-augmented train+val).
    in_eval = trainer_final.evaluate(trainval_eval_ds)
    test_eval = trainer_final.evaluate(test_ds)

    logger.info(
        "%s — In-sample: qloss=%.4f Brier=%.4f Acc=%.4f LL=%.4f MAE=%.4f",
        model_name,
        in_eval["quantile_loss"], in_eval["brier"],
        in_eval["accuracy"], in_eval["log_loss"], in_eval["mae_mu"],
    )
    logger.info(
        "%s — Test: qloss=%.4f Brier=%.4f Acc=%.4f LL=%.4f MAE=%.4f",
        model_name,
        test_eval["quantile_loss"], test_eval["brier"],
        test_eval["accuracy"], test_eval["log_loss"], test_eval["mae_mu"],
    )

    # Write Brier scores.
    n_features = preprocessor_final.numeric_dim
    with brier_path.open("a") as f:
        f.write(
            f"{model_name:<35}{'in_sample':<12}{n_features:>8}"
            f"{in_eval['brier']:>14.6f}{in_eval['accuracy']:>12.4f}"
            f"{in_eval['log_loss']:>12.6f}\n"
        )
        f.write(
            f"{model_name:<35}{'test':<12}{n_features:>8}"
            f"{test_eval['brier']:>14.6f}{test_eval['accuracy']:>12.4f}"
            f"{test_eval['log_loss']:>12.6f}\n"
        )

    # Generate calibration and accuracy-by-prob plots.
    generator = AnalyticsGenerator(output_dir=analytics_dir)

    # Build wrapper arrays for AnalyticsGenerator plot methods.
    for split_name, eval_result in [
        ("in_sample", in_eval),
        ("test", test_eval),
    ]:
        # Create a PrecomputedModel-like wrapper for plot generation.
        from src.stage_2_models.benchmark_models import PrecomputedModel
        probs = eval_result["probs"]
        targets = (
            trainval_eval_ds._target_wins if split_name == "in_sample"
            else test_ds._target_wins
        )
        targets_arr = np.array(targets, dtype=np.float64)
        X_dummy = probs.reshape(-1, 1)  # Dummy X for interface compat.
        precomputed = PrecomputedModel(probs)

        generator._save_calibration_plot(
            precomputed, model_name, X_dummy, targets_arr, split_name,
        )
        generator._save_accuracy_by_prob_plot(
            precomputed, model_name, X_dummy, targets_arr, split_name,
        )

    # ------------------------------------------------------------------
    # MAE analytics
    # ------------------------------------------------------------------
    mae_analytics_dir = Path("src/stage_2_models/mae_analytics")
    mae_analytics_dir.mkdir(parents=True, exist_ok=True)
    mae_analytics_path = mae_analytics_dir / "analytics.txt"

    if mae_analytics_path.exists():
        mae_lines = mae_analytics_path.read_text().splitlines(keepends=True)
        mae_lines = [
            ln for ln in mae_lines if not ln.startswith(model_name)
        ]
        mae_analytics_path.write_text("".join(mae_lines))

    _MAE_HEADER = (
        f"{'Model':<25}{'Split':<14}{'# Regr':>8}"
        f"{'MAE':>12}{'MSE':>14}{'Accuracy':>12}\n"
        f"{'-' * 85}\n"
    )
    if not mae_analytics_path.exists() or mae_analytics_path.stat().st_size == 0:
        mae_analytics_path.write_text(_MAE_HEADER)

    # Point differential analytics using mu predictions.
    for split_name, eval_result, ds in [
        ("in_sample", in_eval, trainval_eval_ds),
        ("test", test_eval, test_ds),
    ]:
        mu = eval_result["params"]["mu"]
        y_diff = np.array(ds._target_diff, dtype=np.float64)

        mae = float(np.mean(np.abs(mu - y_diff)))
        mse = float(np.mean((mu - y_diff) ** 2))
        nonzero = y_diff != 0
        acc = (
            float(np.mean(
                np.sign(mu[nonzero]) == np.sign(y_diff[nonzero])
            ))
            if np.any(nonzero) else 0.0
        )

        with mae_analytics_path.open("a") as f:
            f.write(
                f"{model_name:<25}{split_name:<14}{n_features:>8}"
                f"{mae:>12.4f}{mse:>14.4f}{acc:>12.4f}\n"
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Selected config: %s", best_config)
    logger.info(
        "Retrain epochs: %d (from median best_epoch=%d)",
        n_retrain_epochs, median_best_epoch,
    )
    logger.info("Test quantile loss: %.4f", test_eval["quantile_loss"])
    logger.info("Test Brier: %.4f", test_eval["brier"])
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
        logger.exception("Franken-Normal Transformer training failed!")
        import sys
        sys.exit(1)
