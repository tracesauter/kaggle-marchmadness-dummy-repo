"""Training utilities for the Franken-Normal MLP.

Provides feature preprocessing (NaN imputation + z-score standardization) and
a trainer class with early-stopping, retraining, and evaluation methods.

Classes
-------
FeaturePreprocessor
    NaN imputation via column medians, binary NaN indicators for columns
    exceeding a threshold, and z-score standardization.
FrankenNormalTrainer
    Training loop with mini-batch SGD, composite quantile loss, L1+L2
    regularization, cosine LR schedule, gradient clipping, early stopping,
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

from src.stage_2_models.franken_normal_mlp.model import (
    CompositeQuantileLoss,
    FrankenNormalMLP,
    L1L2Regularization,
    franken_normal_win_prob,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NAN_INDICATOR_THRESHOLD: float = 0.03
_EPSILON: float = 1e-8


# ---------------------------------------------------------------------------
# Feature preprocessing
# ---------------------------------------------------------------------------


class FeaturePreprocessor:
    """NaN imputation + z-score standardization.

    Fit on training data, then apply consistently to validation / test.
    Columns with > 3 % NaN in training get an appended binary indicator.

    Attributes
    ----------
    effective_input_dim : int
        Feature dimension after indicator expansion (available after fit).
    """

    def __init__(self) -> None:
        self._col_medians: np.ndarray | None = None
        self._nan_indicator_cols: list[int] = []
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self.effective_input_dim: int = 0

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit imputation + standardisation on training data and transform.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Training features (may contain NaN).

        Returns
        -------
        ndarray, shape (N, D + K)
            Imputed, indicator-augmented, z-score standardised array.
        """
        # Column medians for imputation
        self._col_medians = np.nanmedian(X, axis=0)
        nan_median_mask = np.isnan(self._col_medians)
        self._col_medians[nan_median_mask] = 0.0

        # Identify columns needing NaN indicators
        nan_rates = np.isnan(X).mean(axis=0)
        self._nan_indicator_cols = list(
            np.where(nan_rates > _NAN_INDICATOR_THRESHOLD)[0]
        )
        if self._nan_indicator_cols:
            logger.info(
                "FeaturePreprocessor: %d columns exceed %.0f%% NaN → adding indicators",
                len(self._nan_indicator_cols),
                _NAN_INDICATOR_THRESHOLD * 100,
            )

        # Impute + add indicators
        X_out = self._impute_and_indicate(X)

        # Z-score standardisation
        self._mean = X_out.mean(axis=0)
        self._std = np.maximum(X_out.std(axis=0), _EPSILON)
        X_out = (X_out - self._mean) / self._std

        self.effective_input_dim = X_out.shape[1]
        logger.info(
            "FeaturePreprocessor: input_dim=%d (original=%d + %d indicators)",
            self.effective_input_dim,
            X.shape[1],
            len(self._nan_indicator_cols),
        )
        return X_out

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted imputation + standardisation.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, D + K)
        """
        X_out = self._impute_and_indicate(X)
        X_out = (X_out - self._mean) / self._std
        return X_out

    def _impute_and_indicate(self, X: np.ndarray) -> np.ndarray:
        """Fill NaN with medians and append binary indicator columns."""
        X_filled = np.where(np.isnan(X), self._col_medians[np.newaxis, :], X)
        if self._nan_indicator_cols:
            indicators = np.isnan(X[:, self._nan_indicator_cols]).astype(np.float64)
            return np.hstack([X_filled, indicators])
        return X_filled


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class FrankenNormalTrainer:
    """Training loop for the Franken-Normal MLP.

    Parameters
    ----------
    model : FrankenNormalMLP
        The model to train.
    device : torch.device
        CPU or CUDA device.
    l1_lambda : float
        L1 regularisation coefficient on weights.
    l2_lambda : float
        L2 regularisation coefficient on weights.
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
    quantiles : tuple[float, ...]
        Quantiles for the composite pinball loss.
    """

    def __init__(
        self,
        model: FrankenNormalMLP,
        device: torch.device,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        batch_size: int = 128,
        max_epochs: int = 300,
        patience: int = 25,
        grad_clip_norm: float = 1.0,
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm

        self.model = model.to(device)
        self.composite_loss = CompositeQuantileLoss(quantiles).to(device)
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
        """Train with early stopping on validation quantile loss.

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
            Keys: best_epoch, best_val_quantile_loss, best_val_brier, history.
        """
        train_loader = self._make_loader(X_train, y_train_diff, shuffle=True)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_val_t = torch.tensor(y_val_diff, dtype=torch.float32, device=self.device)
        y_val_wins = (y_val_diff > 0).astype(np.float64)

        best_val_qloss = float("inf")
        best_val_brier = float("inf")
        best_epoch = 0
        best_state = None
        patience_counter = 0
        history: list[dict] = []

        for epoch in range(1, self.max_epochs + 1):
            train_qloss, train_reg = self._train_epoch(train_loader)

            if math.isnan(train_qloss) or math.isinf(train_qloss):
                logger.warning("Epoch %d: NaN/Inf train loss — stopping early", epoch)
                break

            val_qloss, val_brier = self._eval_epoch(X_val_t, y_val_t, y_val_wins)
            self.scheduler.step()

            history.append({
                "epoch": epoch,
                "train_qloss": train_qloss,
                "train_reg": train_reg,
                "val_qloss": val_qloss,
                "val_brier": val_brier,
            })

            if val_qloss < best_val_qloss:
                best_val_qloss = val_qloss
                best_val_brier = val_brier
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch == 1 or epoch % 25 == 0 or patience_counter == 0:
                logger.info(
                    "Epoch %3d — train_qloss: %.4f  reg: %.6f | "
                    "val_qloss: %.4f  val_brier: %.4f  (best: %.4f @ %d)",
                    epoch, train_qloss, train_reg,
                    val_qloss, val_brier, best_val_qloss, best_epoch,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best val_qloss=%.4f at epoch %d.",
                    epoch, self.patience, best_val_qloss, best_epoch,
                )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_epoch": best_epoch,
            "best_val_quantile_loss": best_val_qloss,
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
            train_qloss, train_reg = self._train_epoch(loader)

            if math.isnan(train_qloss) or math.isinf(train_qloss):
                logger.warning("Retrain epoch %d: NaN/Inf loss — stopping", epoch)
                diverged = True
                break

            self.scheduler.step()
            history.append({
                "epoch": epoch,
                "train_qloss": train_qloss,
                "train_reg": train_reg,
            })

            if epoch == 1 or epoch % 25 == 0 or epoch == n_epochs:
                logger.info(
                    "Retrain epoch %3d/%d — qloss: %.4f  reg: %.6f",
                    epoch, n_epochs, train_qloss, train_reg,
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
            Keys: brier, accuracy, log_loss, quantile_loss, probs.
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            y_t = torch.tensor(y_diff, dtype=torch.float32, device=self.device)
            out = self.model(X_t)
            mu, log_su, log_sd = out["mu"], out["log_sigma_u"], out["log_sigma_d"]

            qloss = float(self.composite_loss(mu, log_su, log_sd, y_t).item())
            probs = franken_normal_win_prob(mu, log_su, log_sd).cpu().numpy()

        brier = float(np.mean((probs - y_wins) ** 2))
        preds = (probs > 0.5).astype(int)
        accuracy = float(np.mean(preds == y_wins))

        probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
        ll = -float(np.mean(
            y_wins * np.log(probs_clipped)
            + (1.0 - y_wins) * np.log(1.0 - probs_clipped)
        ))

        return {
            "brier": brier,
            "accuracy": accuracy,
            "log_loss": ll,
            "quantile_loss": qloss,
            "probs": probs,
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
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            out = self.model(X_t)
            probs = franken_normal_win_prob(
                out["mu"], out["log_sigma_u"], out["log_sigma_d"],
            )
        return probs.cpu().numpy()

    # ------------------------------------------------------------------
    # Predict raw distribution parameters
    # ------------------------------------------------------------------

    def predict_params(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Predict raw Franken-Normal parameters.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        dict with keys ``mu``, ``log_sigma_u``, ``log_sigma_d``, each shape (N,).
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            out = self.model(X_t)
        return {
            "mu": out["mu"].cpu().numpy(),
            "log_sigma_u": out["log_sigma_u"].cpu().numpy(),
            "log_sigma_d": out["log_sigma_d"].cpu().numpy(),
        }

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

    def _train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        """Run one training epoch, return (mean quantile loss, mean reg loss)."""
        self.model.train()
        total_qloss = 0.0
        total_reg = 0.0
        n_batches = 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            out = self.model(X_batch)
            qloss = self.composite_loss(
                out["mu"], out["log_sigma_u"], out["log_sigma_d"], y_batch,
            )
            reg = self.regularization()
            loss = qloss + reg

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            total_qloss += qloss.item()
            total_reg += reg.item()
            n_batches += 1

        return total_qloss / max(n_batches, 1), total_reg / max(n_batches, 1)

    def _eval_epoch(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        y_val_wins: np.ndarray,
    ) -> tuple[float, float]:
        """Evaluate on validation data, return (quantile_loss, brier_score)."""
        self.model.eval()
        with torch.no_grad():
            out = self.model(X_val)
            mu, log_su, log_sd = out["mu"], out["log_sigma_u"], out["log_sigma_d"]
            qloss = float(self.composite_loss(mu, log_su, log_sd, y_val).item())
            probs = franken_normal_win_prob(mu, log_su, log_sd).cpu().numpy()

        brier = float(np.mean((probs - y_val_wins) ** 2))
        return qloss, brier
