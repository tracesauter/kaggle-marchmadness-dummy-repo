"""Modal GPU wrapper for the Franken-Normal Tabular Transformer.

Runs the full training pipeline (hyperparameter tuning + retrain + evaluation)
on a cloud GPU via Modal.

Prerequisites:
    pip install modal
    modal setup          # authenticate once

Usage:
    modal run scripts/modal_train_franken_normal_transformer.py \
        [--n-configs 30]

Results are saved to a Modal Volume and printed to stdout.  Analytics files
are also persisted in the volume at /results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Modal app configuration
# ---------------------------------------------------------------------------

app = modal.App("franken-normal-transformer")

# Resolve project root (parent of scripts/).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Container image: Python 3.11 with all dependencies + local source/data.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "pandas",
        "scipy",
        "pyarrow",
        "matplotlib",
        "catboost",
        "lightgbm",
        "scikit-learn",
        "tqdm",
        "shap",
        "xgboost",
    )
    .add_local_dir(
        str(_PROJECT_ROOT / "src"),
        remote_path="/app/src",
    )
    .add_local_dir(
        str(_PROJECT_ROOT / "scripts"),
        remote_path="/app/scripts",
    )
    .add_local_dir(
        str(_PROJECT_ROOT / "data"),
        remote_path="/app/data",
    )
)

# Persistent volume for saving results (model checkpoints, analytics).
volume = modal.Volume.from_name(
    "march-madness-results", create_if_missing=True,
)


# ---------------------------------------------------------------------------
# GPU training function
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={"/results": volume},
    memory=32768,
)
def train_on_gpu(n_configs: int = 30, batch_size: int = 1024) -> dict:
    """Run the full training pipeline on a GPU.

    Parameters
    ----------
    n_configs : int
        Number of hyperparameter configurations to evaluate.
    batch_size : int
        Mini-batch size (larger batches for GPU efficiency).

    Returns
    -------
    dict with summary metrics and selected config.
    """
    import json
    import logging
    import math
    import os
    import time

    import numpy as np
    import pandas as pd
    import torch

    # Add project to Python path and set working directory.
    sys.path.insert(0, "/app")
    os.chdir("/app")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    logger = logging.getLogger("modal_train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info(
            "GPU memory: %.1f GB",
            torch.cuda.get_device_properties(0).total_memory / 1e9,
        )

    start = time.time()

    # Import after path setup.
    from src.stage_2_models.benchmark_models import DataSplitter
    from src.stage_2_models.franken_normal_transformer.dataset import (
        FeaturePreprocessor,
        FrankenTransformerDataset,
    )
    from src.stage_2_models.franken_normal_transformer.model import (
        FrankenNormalTransformer,
    )
    from src.stage_2_models.franken_normal_transformer.training import (
        FrankenNormalTransformerTrainer,
        _EMBEDDING_DIM_TO_HEADS,
        tune_hyperparameters,
    )
    from scripts.train_franken_normal_transformer import _add_point_diff

    # Load data.
    data_path = Path("/app/data/stage2_dataset.parquet")
    df = pd.read_parquet(data_path)
    logger.info("Dataset: %d rows x %d cols", *df.shape)

    df = _add_point_diff(df)
    logger.info("After point_diff: %d rows", len(df))

    # Split.
    splitter = DataSplitter()
    train, val, test = splitter.split(df)
    trainval = pd.concat([train, val], ignore_index=True)

    # Phase 1: Hyperparameter tuning.
    logger.info("=" * 60)
    logger.info("PHASE 1: HP tuning (%d configs)", n_configs)
    logger.info("=" * 60)

    best_config, best_val_qloss, median_best_epoch, all_results = (
        tune_hyperparameters(
            train_df=train,
            val_df=val,
            device=device,
            n_configs=n_configs,
            batch_size=batch_size,
        )
    )

    phase1_time = time.time() - start
    logger.info("Phase 1: %.1f min", phase1_time / 60)

    # Phase 2: Retrain on train+val.
    logger.info("=" * 60)
    logger.info("PHASE 2: Retrain on train+val")
    logger.info("=" * 60)

    preprocessor = FeaturePreprocessor()
    preprocessor.fit(trainval)

    trainval_ds = FrankenTransformerDataset(
        trainval, preprocessor, augment=True,
    )
    trainval_eval_ds = FrankenTransformerDataset(
        trainval, preprocessor, augment=False,
    )
    test_ds = FrankenTransformerDataset(
        test, preprocessor, augment=False,
    )

    train_aug_size = len(train) * 2
    trainval_aug_size = len(trainval) * 2
    n_retrain = int(math.ceil(
        median_best_epoch * train_aug_size / max(trainval_aug_size, 1)
    ))
    n_retrain = max(n_retrain, 1)

    torch.manual_seed(42)
    np.random.seed(42)

    emb_dim = best_config["embedding_dim"]
    n_heads = _EMBEDDING_DIM_TO_HEADS.get(emb_dim, 2)
    model = FrankenNormalTransformer(
        embedding_dim=emb_dim,
        n_heads=n_heads,
        dropout=best_config["dropout"],
        drop_key=best_config["drop_key"],
    )
    trainer = FrankenNormalTransformerTrainer(
        model=model,
        device=device,
        l1_lambda=best_config["l1_lambda"],
        l2_lambda=best_config["l2_lambda"],
        lambda_curv=best_config["lambda_curv"],
        lr=best_config["lr"],
        batch_size=batch_size,
        max_epochs=n_retrain,
    )
    retrain_result = trainer.retrain(trainval_ds, n_retrain)

    # Phase 3: Evaluate.
    logger.info("=" * 60)
    logger.info("PHASE 3: Evaluation")
    logger.info("=" * 60)

    in_eval = trainer.evaluate(trainval_eval_ds)
    test_eval = trainer.evaluate(test_ds)

    logger.info(
        "In-sample: qloss=%.4f Brier=%.4f Acc=%.4f MAE=%.4f",
        in_eval["quantile_loss"], in_eval["brier"],
        in_eval["accuracy"], in_eval["mae_mu"],
    )
    logger.info(
        "Test: qloss=%.4f Brier=%.4f Acc=%.4f MAE=%.4f",
        test_eval["quantile_loss"], test_eval["brier"],
        test_eval["accuracy"], test_eval["mae_mu"],
    )

    # Save results to volume.
    results_dir = Path("/results/franken_normal_transformer")
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), results_dir / "model.pt")

    with open(results_dir / "preprocessor_stats.json", "w") as f:
        json.dump(preprocessor.get_stats(), f, indent=2)

    summary = {
        "best_config": best_config,
        "median_best_epoch": median_best_epoch,
        "n_retrain_epochs": n_retrain,
        "in_sample": {
            "quantile_loss": in_eval["quantile_loss"],
            "brier": in_eval["brier"],
            "accuracy": in_eval["accuracy"],
            "log_loss": in_eval["log_loss"],
            "mae_mu": in_eval["mae_mu"],
        },
        "test": {
            "quantile_loss": test_eval["quantile_loss"],
            "brier": test_eval["brier"],
            "accuracy": test_eval["accuracy"],
            "log_loss": test_eval["log_loss"],
            "mae_mu": test_eval["mae_mu"],
        },
        "diverged": retrain_result["diverged"],
        "total_time_seconds": time.time() - start,
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    volume.commit()
    logger.info("Results saved to volume at %s", results_dir)

    total_time = time.time() - start
    logger.info(
        "Total time: %.1f seconds (%.1f minutes)",
        total_time, total_time / 60,
    )

    return summary


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(n_configs: int = 30, batch_size: int = 1024):
    """Launch GPU training on Modal.

    Parameters are exposed as CLI flags by Modal automatically:
        modal run script.py --n-configs 30 --batch-size 1024
    """
    print(f"Launching training on Modal (n_configs={n_configs}, "
          f"batch_size={batch_size})")

    result = train_on_gpu.remote(
        n_configs=n_configs,
        batch_size=batch_size,
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best config: {result['best_config']}")
    print(f"Test quantile loss: {result['test']['quantile_loss']:.4f}")
    print(f"Test Brier: {result['test']['brier']:.4f}")
    print(f"Test accuracy: {result['test']['accuracy']:.4f}")
    print(f"Test MAE (mu): {result['test']['mae_mu']:.4f}")
    print(f"Total time: {result['total_time_seconds']:.1f}s "
          f"({result['total_time_seconds']/60:.1f}min)")
    print(f"Diverged: {result['diverged']}")
    print("=" * 60)
