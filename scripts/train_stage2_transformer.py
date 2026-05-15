"""Train the transformer-based Stage 2 tournament prediction model.

Runs three phases:
  Phase 1: Hyperparameter tuning via random search on train→val. Each config
           trains with early stopping; we keep the best config AND its best
           epoch (the epoch that minimized val BCE).
  Phase 2: Retrain on train+val for adjusted epochs (no early stopping). The
           adjusted epoch count = ceil(best_epoch * n_train / n_train_val),
           scaling down because the combined dataset is larger.
  Phase 3: Evaluate on in-sample (train+val) and test; generate analytics.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/train_stage2_transformer.py

Outputs:
    src/stage_2_models/analytics/  — evaluation report, calibration plots
"""

from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

from src.stage_2_models.benchmark_models import DataSplitter  # noqa: E402
from src.stage_2_models.transformer_based_model.dataset import (  # noqa: E402
    FeatureStandardizer,
    TransformerDataset,
)
from src.stage_2_models.transformer_based_model.model import (  # noqa: E402
    TournamentTransformer,
)
from src.stage_2_models.transformer_based_model.training import (  # noqa: E402
    TransformerTrainer,
    _EMBEDDING_DIM_TO_HEADS,
    tune_hyperparameters,
)


def main() -> None:
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    data_path = Path("data/stage2_dataset.parquet")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("Dataset shape: %d rows x %d columns", *df.shape)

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
    model_name = "transformer"

    # ==================================================================
    # PHASE 1: Hyperparameter tuning (random search)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Hyperparameter tuning")
    logger.info("=" * 60)

    tuning_result = tune_hyperparameters(
        train_df=train,
        val_df=val,
        device=device,
    )
    best_config = tuning_result["best_config"]
    best_epoch = tuning_result["best_epoch"]
    logger.info("Best config: %s", best_config)
    logger.info(
        "Best val score: %.4f at epoch %d",
        tuning_result["best_val_score"], best_epoch,
    )

    phase1_elapsed = time.time() - start
    logger.info("Phase 1 complete (%.1fs / %.1f min)", phase1_elapsed, phase1_elapsed / 60)

    # Extract best hyperparameters.
    emb_dim = best_config["embedding_dim"]
    n_heads = best_config.get("n_heads", _EMBEDDING_DIM_TO_HEADS.get(emb_dim, 2))
    dropout = best_config["dropout"]
    drop_key = best_config["drop_key"]
    lr = best_config["lr"]
    l2_default = best_config["l2_default"]
    l2_nan_emb = best_config["l2_nan_emb"]
    lambda_curv = best_config.get("lambda_curv", 0.0)

    l2_config = {
        "default_lambda": l2_default,
        "group_lambdas": {"nan_embedding": l2_nan_emb},
    }

    # ==================================================================
    # PHASE 2: Retrain on train+val with adjusted epochs (no early stopping)
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Retrain on train+val")
    logger.info("=" * 60)

    # Treat best_epoch as a learned hyperparameter. Scale down because
    # train+val is larger than train alone, so each epoch sees more data.
    adjusted_epochs = math.ceil(best_epoch * len(train) / len(trainval))
    logger.info(
        "Adjusted epochs: ceil(%d * %d / %d) = %d",
        best_epoch, len(train), len(trainval), adjusted_epochs,
    )

    # Re-fit standardizer on train+val.
    standardizer_full = FeatureStandardizer()
    standardizer_full.fit(trainval)

    trainval_ds = TransformerDataset(trainval, standardizer_full, augment=True)

    # Fresh model with same architecture.
    torch.manual_seed(42)
    model_final = TournamentTransformer(
        embedding_dim=emb_dim,
        n_heads=n_heads,
        n_attention_blocks=2,
        dropout=dropout,
        drop_key=drop_key,
    )

    trainer_final = TransformerTrainer(
        model=model_final,
        device=device,
        l2_config=l2_config,
        lambda_curv=lambda_curv,
        lr=lr,
        lr_min=1e-5,
        batch_size=128,
        max_epochs=adjusted_epochs,
        patience=adjusted_epochs,  # no early stopping
    )

    retrain_result = trainer_final.retrain(trainval_ds, n_epochs=adjusted_epochs)

    # If retrain diverged with curvature penalty, retry without it.
    if retrain_result.get("diverged", False) and lambda_curv > 0:
        logger.warning(
            "Retrain diverged with lambda_curv=%.4f. "
            "Retrying without curvature penalty.",
            lambda_curv,
        )
        lambda_curv = 0.0
        torch.manual_seed(42)
        model_final = TournamentTransformer(
            embedding_dim=emb_dim,
            n_heads=n_heads,
            n_attention_blocks=2,
            dropout=dropout,
            drop_key=drop_key,
        )
        trainer_final = TransformerTrainer(
            model=model_final,
            device=device,
            l2_config=l2_config,
            lambda_curv=0.0,
            lr=lr,
            lr_min=1e-5,
            batch_size=128,
            max_epochs=adjusted_epochs,
            patience=adjusted_epochs,
        )
        retrain_result = trainer_final.retrain(trainval_ds, n_epochs=adjusted_epochs)

    if retrain_result.get("diverged", False):
        logger.error("Retrain failed even without curvature penalty. Aborting.")
        sys.exit(1)

    logger.info("Phase 2 complete — retrained for %d epochs.", adjusted_epochs)

    # ==================================================================
    # PHASE 3: Evaluate and generate analytics
    # ==================================================================
    logger.info("=" * 60)
    logger.info("PHASE 3: Evaluation and analytics")
    logger.info("=" * 60)

    # Create non-augmented datasets for evaluation.
    trainval_eval_ds = TransformerDataset(trainval, standardizer_full, augment=False)
    test_eval_ds = TransformerDataset(test, standardizer_full, augment=False)

    in_sample = trainer_final.evaluate(trainval_eval_ds, "In-Sample (train+val)")
    test_results = trainer_final.evaluate(test_eval_ds, "Test")

    # Save report and plots.
    TransformerTrainer.save_evaluation_report(
        in_sample, test_results, analytics_dir, model_name,
    )
    TransformerTrainer.generate_plots(
        in_sample, analytics_dir, model_name, "in_sample",
    )
    TransformerTrainer.generate_plots(
        test_results, analytics_dir, model_name, "test",
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("Best config: %s", best_config)
    logger.info("Best epoch (tuning): %d | Adjusted epochs (retrain): %d | lambda_curv: %.4f", best_epoch, adjusted_epochs, lambda_curv)
    logger.info("In-Sample Brier: %.4f | Test Brier: %.4f", in_sample["brier"], test_results["brier"])
    logger.info("In-Sample Accuracy: %.4f | Test Accuracy: %.4f", in_sample["accuracy"], test_results["accuracy"])
    logger.info("All analytics saved to %s", analytics_dir)
    logger.info("Total runtime: %.1f seconds (%.1f minutes)", total_elapsed, total_elapsed / 60)
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Transformer training failed!")
        sys.exit(1)
