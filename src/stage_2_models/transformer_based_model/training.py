"""Training, hyperparameter tuning, evaluation, and analytics for the
transformer-based Stage 2 model.

Provides ``TransformerTrainer`` for single-model training with early stopping,
``tune_hyperparameters`` for random search over a configuration grid, and
evaluation utilities that integrate with the existing ``AnalyticsGenerator``.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.stage_2_models.benchmark_models import (
    AnalyticsGenerator,
    PrecomputedModel,
)
from src.stage_2_models.transformer_based_model.dataset import (
    FeatureStandardizer,
    TransformerDataset,
    collate_fn,
)
from src.stage_2_models.transformer_based_model.hessian_penalty import (
    HessianFrobeniusPenalty,
)
from src.stage_2_models.transformer_based_model.model import (
    DifferentiableBrierScore,
    L2Regularization,
    TournamentTransformer,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Hard-coded mapping from embedding_dim → n_heads.
# Keeps d_head in the 4–8 range, suitable for our 8-position sequence.
_EMBEDDING_DIM_TO_HEADS: dict[int, int] = {
    8: 2,    # d_head = 4
    16: 2,   # d_head = 8
    24: 3,   # d_head = 8
}

# Default hyperparameter search space.
# _DEFAULT_PARAM_GRID: dict[str, list] = {
#     "embedding_dim": [8, 16, 24],
#     "dropout": [0.1, 0.15, 0.2],
#     "drop_key": [0.0, 0.05, 0.1],
#     "l2_default": [0.0005, 0.001],
#     "l2_nan_emb": [0.005, 0.01],
#     "lr": [5e-4, 1e-3],
# }
_DEFAULT_PARAM_GRID: dict[str, list] = {
    "embedding_dim": [8, 16],
    "dropout": [0.1, 0.15, 0.2],
    "drop_key": [0.01, 0.07, 0.11, 0.16],
    "l2_default": [0.0005, 0.001, 0.0015],
    "l2_nan_emb": [0.005, 0.01, 0.0125],
    "lr": [2.5e-4, 1e-3],
    "lambda_curv": [0.0, 0.0015, 0.005],
}

_N_RANDOM_SEARCH: int = 5

# Curvature penalty warmup schedule.
# No curvature penalty for the first _CURV_WARMUP epochs, then linearly
# ramp from 0 to full lambda_curv over _CURV_RAMP epochs.
_CURV_WARMUP: int = 12
_CURV_RAMP: int = 8


# ---------------------------------------------------------------------------
# TransformerTrainer
# ---------------------------------------------------------------------------


class TransformerTrainer:
    """Handles training, evaluation, and analytics for a single model instance.

    Parameters
    ----------
    model:
        The ``TournamentTransformer`` to train.
    device:
        PyTorch device.
    l2_config:
        L2 regularization configuration passed to ``L2Regularization``.
        Keys: ``default_lambda`` (float), ``group_lambdas`` (dict).
    lambda_curv:
        Coefficient for the Hessian Frobenius norm curvature penalty.
        When > 0, the Hutchinson estimator penalizes curvature of the
        model output w.r.t. the pre-attention latent features.  Set to
        0.0 to disable (default).
    curv_warmup_epochs:
        Number of epochs to train without any curvature penalty, allowing
        initial feature representations to emerge.  After warmup, the
        effective lambda ramps linearly from 0 to ``lambda_curv`` over
        ``_CURV_RAMP`` epochs.
    lr:
        Initial learning rate.
    lr_min:
        Minimum learning rate for cosine annealing.
    batch_size:
        Training batch size.
    max_epochs:
        Maximum number of training epochs.
    patience:
        Early stopping patience (epochs without improvement).
    grad_clip_norm:
        Maximum gradient norm for clipping.
    """

    def __init__(
        self,
        model: TournamentTransformer,
        device: torch.device,
        l2_config: dict[str, Any],
        lambda_curv: float = 0.0,
        curv_warmup_epochs: int = _CURV_WARMUP,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        batch_size: int = 128,
        max_epochs: int = 200,
        patience: int = 20,
        grad_clip_norm: float = 1.0,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.lambda_curv = lambda_curv
        self.curv_warmup_epochs = curv_warmup_epochs

        # Optimizer with weight_decay=0 (L2 handled via custom module).
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.0,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=lr_min,
        )
        self.criterion = nn.BCEWithLogitsLoss()
        self.brier_criterion = DifferentiableBrierScore()
        self.l2_module = L2Regularization(
            model,
            default_lambda=l2_config.get("default_lambda", 0.001),
            group_lambdas=l2_config.get("group_lambdas"),
        )

        # Hessian curvature penalty (only instantiated when active).
        self.hessian_penalty: HessianFrobeniusPenalty | None = (
            HessianFrobeniusPenalty() if lambda_curv > 0 else None
        )
        # One-time validation flag: on the first batch with curvature
        # penalty, assert the penalty is non-zero to catch computation
        # graph disconnection early rather than training silently with
        # a zero penalty.
        self._curv_validated = False

    # ------------------------------------------------------------------ #
    #  Curvature warmup
    # ------------------------------------------------------------------ #

    def _effective_lambda_curv(self, epoch: int) -> float:
        """Compute the effective curvature penalty coefficient for an epoch.

        Returns 0 during warmup, linearly ramps from 0 to ``lambda_curv``
        over ``_CURV_RAMP`` epochs after warmup, then returns ``lambda_curv``.
        """
        if self.lambda_curv <= 0:
            return 0.0
        if epoch <= self.curv_warmup_epochs:
            return 0.0
        ramp_epoch = epoch - self.curv_warmup_epochs
        if ramp_epoch >= _CURV_RAMP:
            return self.lambda_curv
        return self.lambda_curv * ramp_epoch / _CURV_RAMP

    # ------------------------------------------------------------------ #
    #  Training with early stopping
    # ------------------------------------------------------------------ #

    @staticmethod
    def _selection_score(metrics: dict[str, float]) -> float:
        """Composite score for epoch selection (lower is better).

        Weights Brier most heavily (competition metric), BCE as a secondary
        calibration signal, and a small accuracy bonus to break ties.
        """
        return (
            0.05 * metrics["bce"]
            + metrics["brier"]
            - 0.001 * metrics["accuracy"]
        )

    def train_with_early_stopping(
        self,
        train_dataset: TransformerDataset,
        val_dataset: TransformerDataset,
    ) -> dict[str, Any]:
        """Train with early stopping on composite validation score.

        Selection heuristic: ``0.05 * BCE + Brier - 0.001 * Accuracy``
        (lower is better).

        Returns
        -------
        dict with keys: ``best_epoch``, ``best_val_score``, ``best_val_bce``,
        ``history``.
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        best_val_score = float("inf")
        best_val_bce = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        epochs_no_improve = 0
        n_diverged_epochs = 0
        total_skipped_batches = 0
        _MAX_DIVERGED_EPOCHS = 3
        _MAX_TOTAL_SKIPPED_BATCHES = 15
        history: list[dict[str, float]] = []
        abandoned = False

        pbar = tqdm(range(1, self.max_epochs + 1), desc="Training", unit="epoch")
        for epoch in pbar:
            # --- Train step ---
            train_metrics = self._train_epoch(train_loader, epoch=epoch)

            # --- Track cumulative skipped batches ---
            total_skipped_batches += int(train_metrics["n_skipped_batches"])

            # --- Check for diverged epoch ---
            if train_metrics["diverged"] > 0.5:
                n_diverged_epochs += 1
                logger.warning(
                    "Epoch %d diverged (%d/%d allowed). "
                    "Skipping validation and early stopping update.",
                    epoch, n_diverged_epochs, _MAX_DIVERGED_EPOCHS,
                )
                if n_diverged_epochs >= _MAX_DIVERGED_EPOCHS:
                    logger.warning(
                        "Config abandoned: %d diverged epochs reached. "
                        "This hyperparameter configuration is numerically "
                        "unstable.",
                        _MAX_DIVERGED_EPOCHS,
                    )
                    abandoned = True
                    break
                # Still step the scheduler so LR schedule stays consistent.
                self.scheduler.step()
                continue

            # --- Check cumulative skipped batches ---
            if total_skipped_batches >= _MAX_TOTAL_SKIPPED_BATCHES:
                logger.warning(
                    "Config abandoned at epoch %d: %d total batches skipped "
                    "(threshold=%d). This hyperparameter configuration is "
                    "numerically unstable.",
                    epoch, total_skipped_batches, _MAX_TOTAL_SKIPPED_BATCHES,
                )
                abandoned = True
                break

            # --- Validation step ---
            val_metrics = self._eval_epoch(val_loader)

            # --- LR scheduler ---
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            # --- Logging ---
            history.append({
                "epoch": epoch,
                "lr": current_lr,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })

            curv_str = (
                f" curv={train_metrics['curvature']:.4f}"
                if self.lambda_curv > 0 else ""
            )
            pbar.set_postfix_str(
                f"LR {current_lr:.1e} | "
                f"Train: loss={train_metrics['loss']:.4f} "
                f"bce={train_metrics['bce']:.4f} "
                f"brier={train_metrics['brier']:.4f}"
                f"{curv_str} "
                f"acc={train_metrics['accuracy']:.4f} | "
                f"Val: bce={val_metrics['bce']:.4f} "
                f"brier={val_metrics['brier']:.4f} "
                f"acc={val_metrics['accuracy']:.4f}"
            )
            logger.info(
                "Epoch %d/%d | LR %.1e | "
                "Train: loss=%.4f bce=%.4f brier=%.4f%s acc=%.4f | "
                "Val: bce=%.4f brier=%.4f acc=%.4f",
                epoch, self.max_epochs, current_lr,
                train_metrics["loss"], train_metrics["bce"],
                train_metrics["brier"], curv_str,
                train_metrics["accuracy"],
                val_metrics["bce"], val_metrics["brier"],
                val_metrics["accuracy"],
            )

            # --- Early stopping on composite score ---
            val_score = self._selection_score(val_metrics)
            if val_score < best_val_score:
                best_val_score = val_score
                best_val_bce = val_metrics["bce"]
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d (patience=%d). "
                        "Best epoch: %d, best val score: %.4f",
                        epoch, self.patience, best_epoch, best_val_score,
                    )
                    break

        if abandoned:
            return {
                "best_epoch": 0,
                "best_val_score": float("inf"),
                "best_val_bce": float("inf"),
                "history": history,
            }

        # Restore best weights.
        self.model.load_state_dict(best_state)
        logger.info(
            "Restored best model from epoch %d (val score=%.4f, val BCE=%.4f).",
            best_epoch, best_val_score, best_val_bce,
        )

        return {
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "best_val_bce": best_val_bce,
            "history": history,
        }

    # ------------------------------------------------------------------ #
    #  Retraining (no early stopping)
    # ------------------------------------------------------------------ #

    def retrain(
        self,
        train_val_dataset: TransformerDataset,
        n_epochs: int,
    ) -> dict[str, Any]:
        """Retrain on combined train+val for a fixed number of epochs.

        Includes the same NaN protection as ``train_with_early_stopping``:
        diverged-epoch detection and cumulative batch skip tracking.  If the
        model becomes numerically unstable, training is aborted early and the
        returned dict includes ``"diverged": True``.

        Returns
        -------
        dict with keys ``history`` and ``diverged`` (bool).
        """
        loader = DataLoader(
            train_val_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            generator=torch.Generator().manual_seed(42),
        )

        history: list[dict[str, float]] = []
        n_diverged_epochs = 0
        total_skipped_batches = 0
        _MAX_DIVERGED_EPOCHS = 3
        _MAX_TOTAL_SKIPPED_BATCHES = 15
        diverged = False

        pbar = tqdm(range(1, n_epochs + 1), desc="Retraining", unit="epoch")
        for epoch in pbar:
            metrics = self._train_epoch(loader, epoch=epoch)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            # --- Track cumulative skipped batches ---
            total_skipped_batches += int(metrics["n_skipped_batches"])

            # --- Check for diverged epoch ---
            if metrics["diverged"] > 0.5:
                n_diverged_epochs += 1
                logger.warning(
                    "Retrain epoch %d diverged (%d/%d allowed).",
                    epoch, n_diverged_epochs, _MAX_DIVERGED_EPOCHS,
                )
                if n_diverged_epochs >= _MAX_DIVERGED_EPOCHS:
                    logger.error(
                        "Retrain aborted: %d diverged epochs reached. "
                        "Model is numerically unstable.",
                        _MAX_DIVERGED_EPOCHS,
                    )
                    diverged = True
                    break
                continue

            # --- Check cumulative skipped batches ---
            if total_skipped_batches >= _MAX_TOTAL_SKIPPED_BATCHES:
                logger.error(
                    "Retrain aborted at epoch %d: %d total batches skipped "
                    "(threshold=%d). Model is numerically unstable.",
                    epoch, total_skipped_batches, _MAX_TOTAL_SKIPPED_BATCHES,
                )
                diverged = True
                break

            history.append({
                "epoch": epoch,
                "lr": current_lr,
                **{f"train_{k}": v for k, v in metrics.items()},
            })

            curv_str = (
                f" curv={metrics['curvature']:.4f}"
                if self.lambda_curv > 0 else ""
            )
            pbar.set_postfix_str(
                f"LR {current_lr:.1e} | "
                f"loss={metrics['loss']:.4f} "
                f"bce={metrics['bce']:.4f} "
                f"brier={metrics['brier']:.4f}"
                f"{curv_str} "
                f"acc={metrics['accuracy']:.4f}"
            )
            logger.info(
                "Retrain %d/%d | LR %.1e | loss=%.4f bce=%.4f brier=%.4f%s acc=%.4f",
                epoch, n_epochs, current_lr,
                metrics["loss"], metrics["bce"], metrics["brier"],
                curv_str, metrics["accuracy"],
            )

        return {"history": history, "diverged": diverged}

    # ------------------------------------------------------------------ #
    #  Evaluation
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        dataset: TransformerDataset,
        split_name: str,
    ) -> dict[str, Any]:
        """Evaluate model on a dataset.

        Returns
        -------
        dict with keys: ``bce``, ``brier``, ``accuracy``, ``log_loss``,
        ``probs`` (np.ndarray), ``targets`` (np.ndarray).
        """
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        self.model.eval()
        all_logits: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        with torch.no_grad():
            for batch in loader:
                batch = _to_device(batch, self.device)
                logits = self.model(batch)["logit"]
                all_logits.append(logits.cpu().numpy())
                all_targets.append(batch["target"].cpu().numpy())

        logits_np = np.concatenate(all_logits)
        targets_np = np.concatenate(all_targets)
        probs = _sigmoid(logits_np)

        # NaN guard: if model outputs are corrupted, report NaN metrics
        # rather than crashing downstream.
        if np.any(~np.isfinite(probs)):
            n_bad = int(np.sum(~np.isfinite(probs)))
            logger.error(
                "%s — %d/%d predictions are NaN/Inf. "
                "Model is numerically unstable. Returning NaN metrics.",
                split_name, n_bad, len(probs),
            )
            return {
                "bce": float("nan"),
                "brier": float("nan"),
                "accuracy": 0.0,
                "log_loss": float("nan"),
                "probs": probs,
                "targets": targets_np,
            }

        bce = float(_bce_loss(logits_np, targets_np))
        brier = float(np.mean((probs - targets_np) ** 2))
        accuracy = float(np.mean((probs > 0.5).astype(int) == targets_np))
        log_loss = float(_log_loss(probs, targets_np))

        logger.info(
            "%s — BCE: %.4f | Brier: %.4f | Accuracy: %.4f | LogLoss: %.4f",
            split_name, bce, brier, accuracy, log_loss,
        )

        return {
            "bce": bce,
            "brier": brier,
            "accuracy": accuracy,
            "log_loss": log_loss,
            "probs": probs,
            "targets": targets_np,
        }

    # ------------------------------------------------------------------ #
    #  Analytics
    # ------------------------------------------------------------------ #

    @staticmethod
    def save_evaluation_report(
        in_sample: dict[str, Any],
        test: dict[str, Any],
        output_dir: Path,
        model_name: str,
    ) -> None:
        """Write evaluation metrics to a text file and append to brier_scores.txt."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Standalone report.
        report_path = output_dir / f"{model_name}_evaluation.txt"
        lines = [
            f"{'=' * 60}",
            f"  {model_name} — Evaluation Report",
            f"{'=' * 60}",
            "",
            f"{'Metric':<20}{'In-Sample':>14}{'Test':>14}",
            f"{'-' * 48}",
            f"{'Brier Score':<20}{in_sample['brier']:>14.6f}{test['brier']:>14.6f}",
            f"{'BCE / Log Loss':<20}{in_sample['bce']:>14.6f}{test['bce']:>14.6f}",
            f"{'Accuracy':<20}{in_sample['accuracy']:>14.4f}{test['accuracy']:>14.4f}",
            f"{'Log Loss':<20}{in_sample['log_loss']:>14.6f}{test['log_loss']:>14.6f}",
            "",
            f"{'=' * 60}",
        ]
        report_path.write_text("\n".join(lines) + "\n")
        logger.info("Saved evaluation report to %s", report_path)

        # Append to shared brier_scores.txt.
        brier_path = output_dir / "brier_scores.txt"
        n_regressors = 82  # effective inputs per feature_groups.txt
        with brier_path.open("a") as f:
            f.write(
                f"{model_name:<25}{'in_sample':<12}{n_regressors:>8}"
                f"{in_sample['brier']:>14.6f}"
                f"{in_sample['accuracy']:>12.4f}"
                f"{in_sample['log_loss']:>12.6f}\n"
            )
            f.write(
                f"{model_name:<25}{'test':<12}{n_regressors:>8}"
                f"{test['brier']:>14.6f}"
                f"{test['accuracy']:>12.4f}"
                f"{test['log_loss']:>12.6f}\n"
            )
        logger.info("Appended to %s", brier_path)

    @staticmethod
    def generate_plots(
        results: dict[str, Any],
        output_dir: Path,
        model_name: str,
        split: str,
    ) -> None:
        """Generate calibration and accuracy-by-probability plots.

        Skips plot generation if probs contain NaN/Inf values.
        """
        probs = results["probs"]
        if np.any(~np.isfinite(probs)):
            logger.warning(
                "Skipping %s %s plots: probs contain NaN/Inf values.",
                model_name, split,
            )
            return

        output_dir.mkdir(parents=True, exist_ok=True)
        generator = AnalyticsGenerator(output_dir=output_dir)
        precomputed = PrecomputedModel(probs)

        generator._save_calibration_plot(
            precomputed, model_name, None, results["targets"], split,
        )
        generator._save_accuracy_by_prob_plot(
            precomputed, model_name, None, results["targets"], split,
        )

    # ------------------------------------------------------------------ #
    #  Internal training helpers
    # ------------------------------------------------------------------ #

    def _train_epoch(self, loader: DataLoader, epoch: int = 0) -> dict[str, float]:
        """Run one training epoch.

        Parameters
        ----------
        loader:
            Training DataLoader.
        epoch:
            Current epoch number (1-indexed). Used for curvature warmup
            scheduling.

        Returns loss, bce, brier, accuracy, curvature, n_skipped_batches
        metrics, and a ``diverged`` flag (1.0 if >25% of batches were
        skipped due to non-finite loss, 0.0 otherwise).
        """
        self.model.train()
        effective_curv = self._effective_lambda_curv(epoch)
        use_curv = effective_curv > 0 and self.hessian_penalty is not None
        total_loss = 0.0
        total_bce = 0.0
        total_brier = 0.0
        total_curv = 0.0
        total_correct = 0
        total_samples = 0
        n_batches = 0
        n_skipped = 0

        for batch in loader:
            n_batches += 1
            batch = _to_device(batch, self.device)
            output = self.model(batch, return_latent=use_curv)
            logits = output["logit"]
            targets = batch["target"]

            bce_loss = self.criterion(logits, targets)
            brier_loss = self.brier_criterion(logits, targets)
            l2_loss = self.l2_module()
            loss = 0.33 * bce_loss + 0.67 * brier_loss + l2_loss

            # Hessian Frobenius norm curvature penalty.
            curv_value = 0.0
            if use_curv:
                assert self.hessian_penalty is not None  # for type checker
                curv_loss = self.hessian_penalty(
                    logits, output["latent_features"],
                )
                loss = loss + effective_curv * curv_loss
                curv_value = curv_loss.item()

                # One-time graph connectivity check.
                if not self._curv_validated:
                    if curv_value == 0.0 and not curv_loss.requires_grad:
                        raise RuntimeError(
                            "Hessian penalty returned zero with no grad — "
                            "computation graph may be disconnected between "
                            "latent_features and logits."
                        )
                    self._curv_validated = True

            # NaN guard: if the loss is NaN/Inf, skip this batch entirely
            # to prevent corrupting model weights via optimizer.step().
            if not torch.isfinite(loss):
                n_skipped += 1
                logger.warning(
                    "Non-finite loss detected (loss=%.4e, bce=%.4e, "
                    "brier=%.4e, curv=%.4e). Skipping batch (%d/%d skipped).",
                    loss.item(), bce_loss.item(), brier_loss.item(),
                    curv_value, n_skipped, n_batches,
                )
                continue

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.grad_clip_norm,
            )
            self.optimizer.step()

            n = targets.shape[0]
            total_loss += loss.item() * n
            total_bce += bce_loss.item() * n
            total_brier += brier_loss.item() * n
            total_curv += curv_value * n
            preds = (logits.detach() > 0.0).long()
            total_correct += (preds == targets.long()).sum().item()
            total_samples += n

        # Flag epoch as diverged if >25% of batches were skipped.
        diverged = n_batches > 0 and n_skipped > 0.25 * n_batches

        if total_samples == 0:
            logger.error("All batches skipped due to non-finite loss.")
            return {
                "loss": float("nan"),
                "bce": float("nan"),
                "brier": float("nan"),
                "curvature": float("nan"),
                "accuracy": 0.0,
                "diverged": 1.0,
                "n_skipped_batches": float(n_skipped),
            }

        return {
            "loss": total_loss / total_samples,
            "bce": total_bce / total_samples,
            "brier": total_brier / total_samples,
            "curvature": total_curv / total_samples,
            "accuracy": total_correct / total_samples,
            "diverged": 1.0 if diverged else 0.0,
            "n_skipped_batches": float(n_skipped),
        }

    def _eval_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Run one evaluation epoch. Returns bce, brier, accuracy metrics."""
        self.model.eval()
        total_bce = 0.0
        total_brier = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for batch in loader:
                batch = _to_device(batch, self.device)
                logits = self.model(batch)["logit"]
                targets = batch["target"]

                bce_loss = self.criterion(logits, targets)
                brier_loss = self.brier_criterion(logits, targets)

                n = targets.shape[0]
                total_bce += bce_loss.item() * n
                total_brier += brier_loss.item() * n
                preds = (logits > 0.0).long()
                total_correct += (preds == targets.long()).sum().item()
                total_samples += n

        return {
            "bce": total_bce / total_samples,
            "brier": total_brier / total_samples,
            "accuracy": total_correct / total_samples,
        }


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------


def tune_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    param_grid: dict[str, list] | None = None,
    n_samples: int = _N_RANDOM_SEARCH,
    max_epochs: int = 400,
    patience: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Random search over hyperparameter configurations.

    Samples ``n_samples`` configurations from ``param_grid``, trains each
    with early stopping, and returns the best configuration.

    Parameters
    ----------
    train_df, val_df:
        Raw DataFrames (pre-split).
    device:
        PyTorch device.
    param_grid:
        Search space. Defaults to ``_DEFAULT_PARAM_GRID``.
    n_samples:
        Number of random configurations to evaluate.
    max_epochs:
        Max epochs per configuration.
    patience:
        Early stopping patience per configuration.
    seed:
        Random seed for reproducible sampling.

    Returns
    -------
    dict with keys: ``best_config``, ``best_val_score``, ``all_results``.
    """
    grid = param_grid or _DEFAULT_PARAM_GRID

    # Build all possible configurations.
    from itertools import product
    keys = list(grid.keys())
    all_configs = [dict(zip(keys, vals)) for vals in product(*grid.values())]

    # Random sample.
    rng = np.random.default_rng(seed)
    if len(all_configs) > n_samples:
        indices = rng.choice(len(all_configs), size=n_samples, replace=False)
        configs = [all_configs[i] for i in indices]
    else:
        configs = all_configs

    logger.info(
        "Hyperparameter tuning: %d configs sampled from %d total.",
        len(configs), len(all_configs),
    )

    best_val_score = float("inf")
    best_config: dict[str, Any] = {}
    best_epoch_overall = 0
    all_results: list[dict[str, Any]] = []

    for i, config in enumerate(configs):
        emb_dim = config["embedding_dim"]
        n_heads = _EMBEDDING_DIM_TO_HEADS.get(emb_dim, 2)
        dropout = config["dropout"]
        drop_key = config["drop_key"]
        lr = config["lr"]
        l2_default = config["l2_default"]
        l2_nan_emb = config["l2_nan_emb"]
        lambda_curv = config.get("lambda_curv", 0.0)

        logger.info(
            "Config %d/%d: emb=%d heads=%d dropout=%.2f drop_key=%.2f "
            "lr=%.1e l2=%.4f l2_nan=%.3f lambda_curv=%.4f",
            i + 1, len(configs), emb_dim, n_heads, dropout, drop_key,
            lr, l2_default, l2_nan_emb, lambda_curv,
        )

        # Fit standardizer on training data.
        standardizer = FeatureStandardizer()
        standardizer.fit(train_df)

        train_ds = TransformerDataset(train_df, standardizer, augment=True)
        val_ds = TransformerDataset(val_df, standardizer, augment=True)

        torch.manual_seed(seed)
        model = TournamentTransformer(
            embedding_dim=emb_dim,
            n_heads=n_heads,
            n_attention_blocks=2,
            dropout=dropout,
            drop_key=drop_key,
        )

        l2_config = {
            "default_lambda": l2_default,
            "group_lambdas": {"nan_embedding": l2_nan_emb},
        }

        trainer = TransformerTrainer(
            model=model,
            device=device,
            l2_config=l2_config,
            lambda_curv=lambda_curv,
            lr=lr,
            lr_min=1e-5,
            batch_size=128,
            max_epochs=max_epochs,
            patience=patience,
        )

        result = trainer.train_with_early_stopping(train_ds, val_ds)
        val_score = result["best_val_score"]

        all_results.append({
            "config": config,
            "best_epoch": result["best_epoch"],
            "best_val_score": val_score,
            "best_val_bce": result["best_val_bce"],
        })

        if val_score < best_val_score:
            best_val_score = val_score
            best_config = config.copy()
            best_config["n_heads"] = n_heads
            best_epoch_overall = result["best_epoch"]

        if val_score == float("inf"):
            logger.info(
                "  → ABANDONED (numerically unstable) | "
                "Best so far: val score=%.4f (epoch=%d)",
                best_val_score, best_epoch_overall,
            )
        else:
            logger.info(
                "  → val score=%.4f (best epoch=%d) | "
                "Best so far: val score=%.4f (epoch=%d)",
                val_score, result["best_epoch"],
                best_val_score, best_epoch_overall,
            )

    logger.info("Best config: %s (val score=%.4f)", best_config, best_val_score)

    return {
        "best_config": best_config,
        "best_val_score": best_val_score,
        "best_epoch": best_epoch_overall,
        "all_results": all_results,
    }


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Move all tensors in a batch dict to the specified device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def _bce_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Binary cross-entropy from logits (numerically stable)."""
    # max(logits, 0) - logits * targets + log(1 + exp(-|logits|))
    relu = np.maximum(logits, 0)
    return float(np.mean(
        relu - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    ))


def _log_loss(probs: np.ndarray, targets: np.ndarray) -> float:
    """Binary cross-entropy from probabilities."""
    probs = np.clip(probs, 1e-15, 1.0 - 1e-15)
    return -float(np.mean(
        targets * np.log(probs) + (1 - targets) * np.log(1 - probs)
    ))
