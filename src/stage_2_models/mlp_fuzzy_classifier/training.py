"""Training utilities for the Fuzzy Classifier MLP.

Provides a trainer class with early-stopping on validation Brier score,
retraining with fixed epochs, evaluation, and four probability-calculation
methods that triangulate the 4 raw sigmoided outputs into a single
P(team A wins) estimate.

Classes
-------
FuzzyClassifierTrainer
    Training loop with mini-batch SGD, composite BCE + confident-wrong
    penalty loss, L1+L2 regularisation, cosine LR schedule, gradient
    clipping, and early stopping.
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
from src.stage_2_models.franken_normal_mlp.training import FeaturePreprocessor  # noqa: F401
from src.stage_2_models.mlp_fuzzy_classifier.model import (
    FuzzyClassifierLoss,
    FuzzyClassifierMLP,
    closest_doubly_stochastic_2x2,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EPSILON: float = 1e-15


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class FuzzyClassifierTrainer:
    """Training loop for the Fuzzy Classifier MLP.

    Parameters
    ----------
    model : FuzzyClassifierMLP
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
    penalty_weight : float
        Coefficient on the confident-wrong agreement penalty.
    """

    def __init__(
        self,
        model: FuzzyClassifierMLP,
        device: torch.device,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        batch_size: int = 128,
        max_epochs: int = 300,
        patience: int = 25,
        grad_clip_norm: float = 1.0,
        penalty_weight: float = 1.0,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm

        self.model = model.to(device)
        self.loss_fn = FuzzyClassifierLoss(penalty_weight).to(device)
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
        y_train_wins: np.ndarray,
        X_val: np.ndarray,
        y_val_wins: np.ndarray,
    ) -> dict:
        """Train with early stopping on validation Brier score.

        Parameters
        ----------
        X_train : ndarray, shape (N_train, D)
            Preprocessed training features.
        y_train_wins : ndarray, shape (N_train,)
            Binary win indicator (1 if team A won).
        X_val : ndarray, shape (N_val, D)
            Preprocessed validation features.
        y_val_wins : ndarray, shape (N_val,)
            Validation binary win indicator.

        Returns
        -------
        dict
            Keys: best_epoch, best_val_brier, history.
        """
        train_loader = self._make_loader(X_train, y_train_wins, shuffle=True)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_val_t = torch.tensor(y_val_wins, dtype=torch.float32, device=self.device)

        best_val_brier = float("inf")
        best_epoch = 0
        best_state = None
        patience_counter = 0
        history: list[dict] = []

        for epoch in range(1, self.max_epochs + 1):
            train_loss, train_reg = self._train_epoch(train_loader)

            if math.isnan(train_loss) or math.isinf(train_loss):
                logger.warning("Epoch %d: NaN/Inf train loss — stopping early", epoch)
                break

            val_loss, val_brier = self._eval_epoch(X_val_t, y_val_t)
            self.scheduler.step()

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_reg": train_reg,
                "val_loss": val_loss,
                "val_brier": val_brier,
            })

            if val_brier < best_val_brier:
                best_val_brier = val_brier
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch == 1 or epoch % 25 == 0 or patience_counter == 0:
                logger.info(
                    "Epoch %3d — train_loss: %.4f  reg: %.6f | "
                    "val_loss: %.4f  val_brier: %.4f  (best: %.4f @ %d)",
                    epoch, train_loss, train_reg,
                    val_loss, val_brier, best_val_brier, best_epoch,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best val_brier=%.4f at epoch %d.",
                    epoch, self.patience, best_val_brier, best_epoch,
                )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_epoch": best_epoch,
            "best_val_brier": best_val_brier,
            "history": history,
        }

    # ------------------------------------------------------------------
    # Retrain (fixed epochs, no validation)
    # ------------------------------------------------------------------

    def retrain(
        self,
        X: np.ndarray,
        y_wins: np.ndarray,
        n_epochs: int,
    ) -> dict:
        """Retrain on combined data with fixed epoch count.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Preprocessed features.
        y_wins : ndarray, shape (N,)
            Binary win indicator.
        n_epochs : int
            Number of training epochs.

        Returns
        -------
        dict
            Keys: history, diverged.
        """
        # Reset optimizer and scheduler for fresh training.
        for group in self.optimizer.param_groups:
            lr = group["lr"]
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.0)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=1e-5,
        )

        loader = self._make_loader(X, y_wins, shuffle=True)
        history: list[dict] = []
        diverged = False

        for epoch in range(1, n_epochs + 1):
            train_loss, train_reg = self._train_epoch(loader)

            if math.isnan(train_loss) or math.isinf(train_loss):
                logger.warning("Retrain epoch %d: NaN/Inf loss — stopping", epoch)
                diverged = True
                break

            self.scheduler.step()
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_reg": train_reg,
            })

            if epoch == 1 or epoch % 25 == 0 or epoch == n_epochs:
                logger.info(
                    "Retrain epoch %3d/%d — loss: %.4f  reg: %.6f",
                    epoch, n_epochs, train_loss, train_reg,
                )

        return {"history": history, "diverged": diverged}

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X: np.ndarray,
        y_wins: np.ndarray,
    ) -> dict:
        """Evaluate model on a dataset.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Preprocessed features.
        y_wins : ndarray, shape (N,)
            Binary win indicator.

        Returns
        -------
        dict
            Keys: brier, accuracy, log_loss, probs_method{1..4}, raw_outputs.
        """
        raw = self.predict_raw(X)
        result: dict[str, object] = {"raw_outputs": raw}

        for method in (1, 2, 3, 4):
            probs = self.predict_proba(X, method=method)
            result[f"probs_method{method}"] = probs

        # Primary metrics use method 1.
        probs_m1 = result["probs_method1"]
        assert isinstance(probs_m1, np.ndarray)

        result["brier"] = float(np.mean((probs_m1 - y_wins) ** 2))
        preds = (probs_m1 > 0.5).astype(int)
        result["accuracy"] = float(np.mean(preds == y_wins))

        probs_clipped = np.clip(probs_m1, _EPSILON, 1.0 - _EPSILON)
        result["log_loss"] = -float(np.mean(
            y_wins * np.log(probs_clipped)
            + (1.0 - y_wins) * np.log(1.0 - probs_clipped)
        ))

        return result

    # ------------------------------------------------------------------
    # Predict win probabilities
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray, method: int = 1) -> np.ndarray:
        """Predict P(team A wins) using one of 4 aggregation methods.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Preprocessed features.
        method : int
            Aggregation method (1-4).

        Returns
        -------
        ndarray, shape (N,)
        """
        raw = self.predict_raw(X)
        p_a = raw["p_a_wins"]
        p_a_not = raw["p_a_not_wins"]
        p_b = raw["p_b_wins"]
        p_b_not = raw["p_b_not_wins"]

        if method == 1:
            return self._predict_method1(p_a, p_b)
        elif method == 2:
            return self._predict_method2(p_a, p_a_not, p_b, p_b_not)
        elif method == 3:
            return self._predict_method3(p_a, p_a_not, p_b, p_b_not)
        elif method == 4:
            return self._predict_method4(p_a, p_a_not, p_b, p_b_not)
        else:
            raise ValueError(f"method must be 1-4, got {method}")

    @staticmethod
    def _predict_method1(
        p_a: np.ndarray, p_b: np.ndarray,
    ) -> np.ndarray:
        """P = p_a_wins / (p_a_wins + p_b_wins)."""
        denom = p_a + p_b
        denom = np.maximum(denom, _EPSILON)
        return p_a / denom

    @staticmethod
    def _predict_method2(
        p_a: np.ndarray, p_a_not: np.ndarray,
        p_b: np.ndarray, p_b_not: np.ndarray,
    ) -> np.ndarray:
        """P = closest_doubly_stochastic_2x2(M)[0, 0]."""
        N = len(p_a)
        result = np.empty(N, dtype=np.float64)
        for i in range(N):
            M = np.array([
                [p_a[i], p_b[i]],
                [p_a_not[i], p_b_not[i]],
            ])
            result[i] = closest_doubly_stochastic_2x2(M)[0, 0]
        return result

    @staticmethod
    def _predict_method3(
        p_a: np.ndarray, p_a_not: np.ndarray,
        p_b: np.ndarray, p_b_not: np.ndarray,
    ) -> np.ndarray:
        """Shrink method-1 toward 0.5 by inconsistency measure."""
        N = len(p_a)
        result = np.empty(N, dtype=np.float64)
        for i in range(N):
            M = np.array([
                [p_a[i], p_b[i]],
                [p_a_not[i], p_b_not[i]],
            ])
            MDD = closest_doubly_stochastic_2x2(M)
            delta = M - MDD
            dist_2 = (delta ** 2).sum()
            denom = p_a[i] + p_b[i]
            p_prelim = p_a[i] / max(denom, _EPSILON)
            result[i] = p_prelim * (1.0 - dist_2) + 0.5 * dist_2
        return result

    @staticmethod
    def _predict_method4(
        p_a: np.ndarray, p_a_not: np.ndarray,
        p_b: np.ndarray, p_b_not: np.ndarray,
    ) -> np.ndarray:
        """Shrink raw p_a_wins toward 0.5 by inconsistency measure."""
        N = len(p_a)
        result = np.empty(N, dtype=np.float64)
        for i in range(N):
            M = np.array([
                [p_a[i], p_b[i]],
                [p_a_not[i], p_b_not[i]],
            ])
            MDD = closest_doubly_stochastic_2x2(M)
            delta = M - MDD
            dist_2 = (delta ** 2).sum()
            result[i] = p_a[i] * (1.0 - dist_2) + 0.5 * dist_2
        return result

    # ------------------------------------------------------------------
    # Predict raw outputs
    # ------------------------------------------------------------------

    def predict_raw(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Predict raw sigmoided outputs.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        dict with keys ``p_a_wins``, ``p_a_not_wins``, ``p_b_wins``,
        ``p_b_not_wins``, each shape (N,).
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            out = self.model(X_t)
        return {
            k: v.cpu().numpy() for k, v in out.items()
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
        """Run one training epoch, return (mean loss, mean reg loss)."""
        self.model.train()
        total_loss = 0.0
        total_reg = 0.0
        n_batches = 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            out = self.model(X_batch)
            loss = self.loss_fn(out, y_batch)
            reg = self.regularization()
            total = loss + reg

            self.optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            total_loss += loss.item()
            total_reg += reg.item()
            n_batches += 1

        return total_loss / max(n_batches, 1), total_reg / max(n_batches, 1)

    def _eval_epoch(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
    ) -> tuple[float, float]:
        """Evaluate on validation data, return (loss, brier_score)."""
        self.model.eval()
        with torch.no_grad():
            out = self.model(X_val)
            loss = float(self.loss_fn(out, y_val).item())

            # Brier via method 1: p_a / (p_a + p_b).
            p_a = out["p_a_wins"]
            p_b = out["p_b_wins"]
            denom = (p_a + p_b).clamp(min=_EPSILON)
            probs = (p_a / denom).cpu().numpy()

        y_np = y_val.cpu().numpy()
        brier = float(np.mean((probs - y_np) ** 2))
        return loss, brier
