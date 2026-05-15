"""Training utilities for the Unconstrained Quantile MLP.

Provides a trainer class with early-stopping, retraining, and evaluation
methods.  Feature preprocessing is delegated to
:class:`~src.stage_2_models.franken_normal_mlp.training.FeaturePreprocessor`.

Classes
-------
UnconstrainedQuantileTrainer
    Training loop with mini-batch SGD, pinball loss, ordering penalty, L1+L2
    regularisation, cosine LR schedule, gradient clipping, early stopping,
    and divergence detection.
"""

from __future__ import annotations

import copy
import logging
import math

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from src.stage_2_models.franken_normal_mlp.model import L1L2Regularization
from src.stage_2_models.unconstrained_quantile_mlp.model import (
    OrderingPenalty,
    PinballLoss,
    UnconstrainedQuantileMLP,
    _QUANTILE_LEVELS,
    quantiles_to_win_prob,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class UnconstrainedQuantileTrainer:
    """Training loop for the Unconstrained Quantile MLP.

    Parameters
    ----------
    model : UnconstrainedQuantileMLP
        The model to train.
    device : torch.device
        CPU or CUDA device.
    l1_lambda : float
        L1 regularisation coefficient on weights.
    l2_lambda : float
        L2 regularisation coefficient on weights.
    ordering_penalty_weight : float
        Weight for the quantile ordering penalty.
    lr : float
        Initial learning rate for AdamW.
    lr_min : float
        Minimum learning rate for cosine annealing.
    batch_size : int
        Mini-batch size.
    max_epochs : int
        Maximum training epochs.
    patience : int
        Early-stopping patience (epochs without val improvement).
    grad_clip_norm : float
        Max norm for gradient clipping.
    quantile_levels : tuple[float, ...]
        Quantiles for the pinball loss.
    quantile_weights : tuple[float, ...] | None
        Per-quantile weights for the pinball loss.
    """

    def __init__(
        self,
        model: UnconstrainedQuantileMLP,
        device: torch.device,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
        ordering_penalty_weight: float = 0.1,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        batch_size: int = 128,
        max_epochs: int = 300,
        patience: int = 25,
        grad_clip_norm: float = 1.0,
        quantile_levels: tuple[float, ...] = _QUANTILE_LEVELS,
        quantile_weights: tuple[float, ...] | None = None,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm

        self.model = model.to(device)
        self.pinball_loss = PinballLoss(quantile_levels, quantile_weights).to(device)
        self.ordering_penalty = OrderingPenalty(weight=ordering_penalty_weight).to(device)
        self.regularization = L1L2Regularization(model, l1_lambda, l2_lambda).to(device)
        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=lr_min,
        )

    # ------------------------------------------------------------------
    # Train with early stopping
    # ------------------------------------------------------------------

    def train_with_early_stopping(
        self,
        X_train: np.ndarray,
        y_train_diff: np.ndarray,
        X_val: np.ndarray,
        y_val_diff: np.ndarray,
    ) -> dict:
        """Train with early stopping on validation pinball loss.

        Parameters
        ----------
        X_train : ndarray, shape (N_train, D)
            Preprocessed training features.
        y_train_diff : ndarray, shape (N_train,)
            Point differential targets (team A - team B).
        X_val : ndarray, shape (N_val, D)
            Preprocessed validation features.
        y_val_diff : ndarray, shape (N_val,)
            Validation point differential targets.

        Returns
        -------
        dict
            Keys: best_epoch, best_val_pinball_loss, best_val_brier, history.
        """
        train_loader = self._make_loader(X_train, y_train_diff, shuffle=True)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_val_t = torch.tensor(y_val_diff, dtype=torch.float32, device=self.device)
        y_val_wins = (y_val_diff > 0).astype(np.float64)

        best_val_ploss = float("inf")
        best_val_brier = float("inf")
        best_epoch = 0
        best_state = None
        patience_counter = 0
        history: list[dict] = []

        for epoch in range(1, self.max_epochs + 1):
            train_ploss, train_ord, train_reg = self._train_epoch(train_loader)

            if math.isnan(train_ploss) or math.isinf(train_ploss):
                logger.warning("Epoch %d: NaN/Inf train loss — stopping early", epoch)
                break

            val_ploss, val_brier = self._eval_epoch(X_val_t, y_val_t, y_val_wins)
            self.scheduler.step()

            history.append({
                "epoch": epoch,
                "train_pinball": train_ploss,
                "train_ordering": train_ord,
                "train_reg": train_reg,
                "val_pinball": val_ploss,
                "val_brier": val_brier,
            })

            if val_ploss < best_val_ploss:
                best_val_ploss = val_ploss
                best_val_brier = val_brier
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch == 1 or epoch % 25 == 0 or patience_counter == 0:
                logger.info(
                    "Epoch %3d — train_pinball: %.4f  ordering: %.6f  reg: %.6f | "
                    "val_pinball: %.4f  val_brier: %.4f  (best: %.4f @ %d)",
                    epoch, train_ploss, train_ord, train_reg,
                    val_ploss, val_brier, best_val_ploss, best_epoch,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best val_pinball=%.4f at epoch %d.",
                    epoch, self.patience, best_val_ploss, best_epoch,
                )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_epoch": best_epoch,
            "best_val_pinball_loss": best_val_ploss,
            "best_val_brier": best_val_brier,
            "history": history,
        }

    # ------------------------------------------------------------------
    # Retrain (fixed epochs, no validation)
    # ------------------------------------------------------------------

    def retrain(
        self,
        X: np.ndarray,
        y_diff: np.ndarray,
        n_epochs: int,
    ) -> dict:
        """Retrain on combined data with fixed epoch count.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Preprocessed features.
        y_diff : ndarray, shape (N,)
            Point differential targets.
        n_epochs : int
            Number of training epochs.

        Returns
        -------
        dict
            Keys: history, diverged.
        """
        # Reset optimizer and scheduler for fresh training
        for group in self.optimizer.param_groups:
            lr = group["lr"]
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.0)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=1e-5,
        )

        loader = self._make_loader(X, y_diff, shuffle=True)
        history: list[dict] = []
        diverged = False

        for epoch in range(1, n_epochs + 1):
            train_ploss, train_ord, train_reg = self._train_epoch(loader)

            if math.isnan(train_ploss) or math.isinf(train_ploss):
                logger.warning("Retrain epoch %d: NaN/Inf loss — stopping", epoch)
                diverged = True
                break

            self.scheduler.step()
            history.append({
                "epoch": epoch,
                "train_pinball": train_ploss,
                "train_ordering": train_ord,
                "train_reg": train_reg,
            })

            if epoch == 1 or epoch % 25 == 0 or epoch == n_epochs:
                logger.info(
                    "Retrain epoch %3d/%d — pinball: %.4f  ordering: %.6f  reg: %.6f",
                    epoch, n_epochs, train_ploss, train_ord, train_reg,
                )

        return {"history": history, "diverged": diverged}

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X: np.ndarray,
        y_diff: np.ndarray,
        y_wins: np.ndarray,
    ) -> dict:
        """Evaluate model on a dataset.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Preprocessed features.
        y_diff : ndarray, shape (N,)
            Point differential.
        y_wins : ndarray, shape (N,)
            Binary win indicator.

        Returns
        -------
        dict
            Keys: brier, accuracy, log_loss, pinball_loss, probs,
            quantile_predictions.
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            y_t = torch.tensor(y_diff, dtype=torch.float32, device=self.device)
            preds = self.model(X_t)

            ploss = float(self.pinball_loss(preds, y_t).item())
            q_preds = preds.cpu().numpy()

        probs = quantiles_to_win_prob(q_preds)

        brier = float(np.mean((probs - y_wins) ** 2))
        binary_preds = (probs > 0.5).astype(int)
        accuracy = float(np.mean(binary_preds == y_wins))

        probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
        ll = -float(np.mean(
            y_wins * np.log(probs_clipped)
            + (1.0 - y_wins) * np.log(1.0 - probs_clipped)
        ))

        return {
            "brier": brier,
            "accuracy": accuracy,
            "log_loss": ll,
            "pinball_loss": ploss,
            "probs": probs,
            "quantile_predictions": q_preds,
        }

    # ------------------------------------------------------------------
    # Predict win probabilities
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict P(team A wins) for preprocessed features.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N,)
        """
        q_preds = self.predict_quantiles(X)
        return quantiles_to_win_prob(q_preds)

    # ------------------------------------------------------------------
    # Predict raw quantile values
    # ------------------------------------------------------------------

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        """Predict quantile values for preprocessed features.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, n_quantiles)
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            preds = self.model(X_t)
        return preds.cpu().numpy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_loader(
        self, X: np.ndarray, y: np.ndarray, shuffle: bool,
    ) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle)

    def _train_epoch(
        self, loader: DataLoader,
    ) -> tuple[float, float, float]:
        """Run one training epoch.

        Returns
        -------
        (mean_pinball_loss, mean_ordering_penalty, mean_reg_loss)
        """
        self.model.train()
        total_ploss = 0.0
        total_ord = 0.0
        total_reg = 0.0
        n_batches = 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            preds = self.model(X_batch)
            ploss = self.pinball_loss(preds, y_batch)
            ord_pen = self.ordering_penalty(preds)
            reg = self.regularization()
            loss = ploss + ord_pen + reg

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            total_ploss += ploss.item()
            total_ord += ord_pen.item()
            total_reg += reg.item()
            n_batches += 1

        denom = max(n_batches, 1)
        return total_ploss / denom, total_ord / denom, total_reg / denom

    def _eval_epoch(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        y_val_wins: np.ndarray,
    ) -> tuple[float, float]:
        """Evaluate on validation data.

        Returns
        -------
        (pinball_loss, brier_score)
        """
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_val)
            ploss = float(self.pinball_loss(preds, y_val).item())
            q_preds = preds.cpu().numpy()

        probs = quantiles_to_win_prob(q_preds)
        brier = float(np.mean((probs - y_val_wins) ** 2))
        return ploss, brier
