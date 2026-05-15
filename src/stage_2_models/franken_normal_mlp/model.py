"""Franken-Normal MLP for Stage 2 tournament point-differential prediction.

The Franken-Normal distribution stitches the left half of N(mu, sigma_d^2) with
the right half of N(mu, sigma_u^2).  An MLP predicts (mu, log_sigma_u,
log_sigma_d) per matchup and is trained with composite L1-style quantile
penalties on {0.10, 0.25, 0.50, 0.75, 0.90}.

Classes
-------
QuantilePenaltyFunction
    Custom autograd function implementing pinball loss through the
    Franken-Normal inverse CDF with analytical backward.
QuantileLoss
    nn.Module wrapper around QuantilePenaltyFunction for a single quantile.
CompositeQuantileLoss
    Sums multiple QuantileLoss instances (one per target quantile).
L1L2Regularization
    nn.Module computing L1 + L2 penalties on model weights (not biases).
FrankenNormalMLP
    Multi-layer perceptron producing (mu, log_sigma_u, log_sigma_d).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm as scipy_norm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_Z_CLIP: float = 10.0
_EPSILON: float = 1e-8


# ---------------------------------------------------------------------------
# Franken-Normal win probability (differentiable, PyTorch)
# ---------------------------------------------------------------------------


def franken_normal_win_prob(
    mu: torch.Tensor,
    log_sigma_u: torch.Tensor,
    log_sigma_d: torch.Tensor,
) -> torch.Tensor:
    """Compute P(point_diff > 0) under the Franken-Normal distribution.

    When mu >= 0, zero lies on the left (sigma_d) side:
        P(X > 0) = Phi(mu / sigma_d)
    When mu < 0, zero lies on the right (sigma_u) side:
        P(X > 0) = Phi(mu / sigma_u)

    Parameters
    ----------
    mu : Tensor, shape (N,)
    log_sigma_u : Tensor, shape (N,)
    log_sigma_d : Tensor, shape (N,)

    Returns
    -------
    Tensor, shape (N,)
        Win probabilities in (0, 1).
    """
    sigma_u = torch.exp(log_sigma_u).clamp(min=_EPSILON)
    sigma_d = torch.exp(log_sigma_d).clamp(min=_EPSILON)

    z = torch.where(mu >= 0, mu / sigma_d, mu / sigma_u)
    z = z.clamp(-_Z_CLIP, _Z_CLIP)

    # Phi(z) = 0.5 * erfc(-z / sqrt(2))
    return 0.5 * torch.erfc(-z / math.sqrt(2.0))


def franken_normal_win_prob_np(
    mu: np.ndarray,
    log_sigma_u: np.ndarray,
    log_sigma_d: np.ndarray,
) -> np.ndarray:
    """NumPy version of franken_normal_win_prob for evaluation."""
    sigma_u = np.maximum(np.exp(log_sigma_u), _EPSILON)
    sigma_d = np.maximum(np.exp(log_sigma_d), _EPSILON)
    z = np.where(mu >= 0, mu / sigma_d, mu / sigma_u)
    z = np.clip(z, -_Z_CLIP, _Z_CLIP)
    return scipy_norm.cdf(z)


# ---------------------------------------------------------------------------
# Custom autograd function: quantile (pinball) penalty
# ---------------------------------------------------------------------------


class QuantilePenaltyFunction(torch.autograd.Function):
    """Pinball loss through the Franken-Normal inverse CDF.

    For a given quantile q, the Franken-Normal quantile function is:
        F^{-1}(q) = mu + sigma_d * Phi^{-1}(q)   if q < 0.5
                     mu + sigma_u * Phi^{-1}(q)   if q >= 0.5

    The pinball loss penalises residual = y - F^{-1}(q) asymmetrically:
        L = q * residual           if residual >= 0
            (q - 1) * residual     if residual < 0

    Analytical gradients are propagated through mu, log_sigma_u, log_sigma_d.
    """

    @staticmethod
    def forward(
        ctx: Any,
        mu: torch.Tensor,
        log_sigma_u: torch.Tensor,
        log_sigma_d: torch.Tensor,
        y: torch.Tensor,
        quantile_value: float,
        ppf_at_quantile: float,
    ) -> torch.Tensor:
        uses_sigma_d = quantile_value < 0.5

        if uses_sigma_d:
            sigma = torch.exp(log_sigma_d)
        else:
            sigma = torch.exp(log_sigma_u)

        y_hat = mu + sigma * ppf_at_quantile
        residual = y - y_hat

        element_loss = torch.where(
            residual >= 0,
            quantile_value * residual,
            (quantile_value - 1.0) * residual,
        )

        # Save for backward
        ctx.save_for_backward(residual, sigma)
        ctx.quantile_value = quantile_value
        ctx.ppf_at_quantile = ppf_at_quantile
        ctx.uses_sigma_d = uses_sigma_d
        ctx.batch_size = mu.shape[0]

        return element_loss.mean()

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        residual, sigma = ctx.saved_tensors
        q = ctx.quantile_value
        ppf = ctx.ppf_at_quantile
        N = ctx.batch_size

        # d(pinball)/d(y_hat):
        #   residual >= 0 → d/d(y_hat) = -q
        #   residual <  0 → d/d(y_hat) = -(q - 1) = 1 - q
        d_loss_d_yhat = torch.where(
            residual >= 0,
            torch.tensor(-q, dtype=residual.dtype, device=residual.device),
            torch.tensor(1.0 - q, dtype=residual.dtype, device=residual.device),
        )

        scale = grad_output / N

        # d(y_hat)/d(mu) = 1
        grad_mu = scale * d_loss_d_yhat

        # d(y_hat)/d(log_sigma) = sigma * ppf  (only for the active sigma)
        grad_log_sigma = scale * d_loss_d_yhat * sigma * ppf

        if ctx.uses_sigma_d:
            grad_log_sigma_u = torch.zeros_like(grad_mu)
            grad_log_sigma_d = grad_log_sigma
        else:
            grad_log_sigma_u = grad_log_sigma
            grad_log_sigma_d = torch.zeros_like(grad_mu)

        return grad_mu, grad_log_sigma_u, grad_log_sigma_d, None, None, None


# ---------------------------------------------------------------------------
# QuantileLoss (nn.Module wrapper for a single quantile)
# ---------------------------------------------------------------------------


class QuantileLoss(nn.Module):
    """Pinball loss for a single quantile of the Franken-Normal distribution.

    Parameters
    ----------
    quantile_value : float
        Target quantile in (0, 1).
    """

    def __init__(self, quantile_value: float) -> None:
        super().__init__()
        if not 0.0 < quantile_value < 1.0:
            raise ValueError(f"quantile_value must be in (0, 1), got {quantile_value}")
        self.quantile_value = quantile_value
        self.ppf_at_quantile: float = float(scipy_norm.ppf(quantile_value))

    def forward(
        self,
        mu: torch.Tensor,
        log_sigma_u: torch.Tensor,
        log_sigma_d: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return QuantilePenaltyFunction.apply(
            mu, log_sigma_u, log_sigma_d, y,
            self.quantile_value, self.ppf_at_quantile,
        )


# ---------------------------------------------------------------------------
# CompositeQuantileLoss (sums over multiple quantiles)
# ---------------------------------------------------------------------------


class CompositeQuantileLoss(nn.Module):
    """Sum of pinball losses across multiple quantiles.

    Parameters
    ----------
    quantiles : tuple[float, ...]
        Target quantiles, default (0.1, 0.25, 0.5, 0.75, 0.9).
    weights : tuple[float, ...] | None
        Per-quantile weights.  If None, equal weighting (1/len(quantiles)).
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
        weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.quantiles = quantiles
        if weights is None:
            self.weights = tuple(1.0 / len(quantiles) for _ in quantiles)
        else:
            if len(weights) != len(quantiles):
                raise ValueError("weights must match quantiles in length")
            self.weights = weights

        self.losses = nn.ModuleList(
            [QuantileLoss(q) for q in quantiles]
        )

    def forward(
        self,
        mu: torch.Tensor,
        log_sigma_u: torch.Tensor,
        log_sigma_d: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        total = torch.tensor(0.0, dtype=mu.dtype, device=mu.device)
        for w, loss_fn in zip(self.weights, self.losses):
            total = total + w * loss_fn(mu, log_sigma_u, log_sigma_d, y)
        return total


# ---------------------------------------------------------------------------
# L1 + L2 regularization on model weights
# ---------------------------------------------------------------------------


class L1L2Regularization(nn.Module):
    """L1 and L2 weight penalties (excludes bias parameters).

    Parameters
    ----------
    model : nn.Module
        The model whose parameters are penalised.
    l1_lambda : float
        L1 penalty coefficient.
    l2_lambda : float
        L2 penalty coefficient.
    """

    def __init__(
        self,
        model: nn.Module,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
    ) -> None:
        super().__init__()
        self.model = model
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda

    def forward(self) -> torch.Tensor:
        l1_term = torch.tensor(0.0, device=next(self.model.parameters()).device)
        l2_term = torch.tensor(0.0, device=next(self.model.parameters()).device)

        for name, param in self.model.named_parameters():
            if "bias" in name:
                continue
            l1_term = l1_term + param.abs().sum()
            l2_term = l2_term + (param ** 2).sum()

        return self.l1_lambda * l1_term + self.l2_lambda * l2_term


# ---------------------------------------------------------------------------
# FrankenNormalMLP
# ---------------------------------------------------------------------------


class FrankenNormalMLP(nn.Module):
    """Multi-layer perceptron producing Franken-Normal parameters.

    Architecture: ``[Linear → GELU → Dropout] × n_layers`` then ``Linear → 3``.

    Parameters
    ----------
    input_dim : int
        Number of input features (after imputation / indicator expansion).
    hidden_dims : tuple[int, ...]
        Width of each hidden layer.
    dropout : float
        Dropout probability after each hidden layer.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32, 16),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 3))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (N, input_dim)

        Returns
        -------
        dict with keys ``mu``, ``log_sigma_u``, ``log_sigma_d``, each shape (N,).
        """
        out = self.network(x)
        return {
            "mu": out[:, 0],
            "log_sigma_u": out[:, 1],
            "log_sigma_d": out[:, 2],
        }
