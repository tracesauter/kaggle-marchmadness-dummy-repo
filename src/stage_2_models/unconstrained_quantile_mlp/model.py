"""Unconstrained Quantile MLP for Stage 2 tournament point-differential prediction.

Directly predicts quantile values of the conditional point-differential
distribution without assuming a parametric form.  An MLP outputs one value per
target quantile, trained with pinball (quantile) loss and a soft ordering
penalty that discourages quantile crossings.

Win probabilities are derived by fitting a monotone cubic spline (PCHIP) to the
predicted quantiles and root-finding where the implied CDF crosses zero.

Classes
-------
PinballLoss
    Composite pinball loss across multiple quantiles.
OrderingPenaltyFunction
    Custom autograd function applying +1/-1 gradients to violated quantile pairs.
OrderingPenalty
    nn.Module wrapper around OrderingPenaltyFunction.
UnconstrainedQuantileMLP
    Multi-layer perceptron producing one output per target quantile.

Functions
---------
quantiles_to_win_prob
    Convert quantile predictions to P(TeamA wins) via spline interpolation.
quantiles_to_median_prediction
    Extract the median (q=0.50) quantile as a point-differential prediction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.375, 0.50, 0.625, 0.75, 0.90)
_N_QUANTILES: int = len(_QUANTILE_LEVELS)
_WIN_PROB_FLOOR: float = 0.05
_WIN_PROB_CEIL: float = 0.95
_QUANTILE_LEVELS_NP: np.ndarray = np.array(_QUANTILE_LEVELS)


# ---------------------------------------------------------------------------
# Pinball (quantile) loss
# ---------------------------------------------------------------------------


class PinballLoss(nn.Module):
    """Composite pinball loss across multiple quantiles.

    For each quantile q with prediction p and observation y::

        L_q = (y - p) * q       if y >= p
              (p - y) * (1 - q)  if y < p

    The total loss is a weighted mean across quantiles, averaged over the batch.

    Parameters
    ----------
    quantile_levels : tuple[float, ...]
        Target quantiles in (0, 1).
    weights : tuple[float, ...] | None
        Per-quantile weights.  If None, equal weighting ``1 / n_quantiles``.
    """

    def __init__(
        self,
        quantile_levels: tuple[float, ...] = _QUANTILE_LEVELS,
        weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        n = len(quantile_levels)
        if weights is None:
            weights = tuple(1.0 / n for _ in quantile_levels)
        if len(weights) != n:
            raise ValueError("weights must match quantile_levels in length")

        # Register as buffers so they move with .to(device)
        self.register_buffer(
            "quantile_levels_t",
            torch.tensor(quantile_levels, dtype=torch.float32).unsqueeze(0),  # (1, Q)
        )
        self.register_buffer(
            "weights_t",
            torch.tensor(weights, dtype=torch.float32).unsqueeze(0),  # (1, Q)
        )

    def forward(
        self,
        predictions: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Compute composite pinball loss.

        Parameters
        ----------
        predictions : Tensor, shape (N, Q)
            Predicted quantile values.
        y : Tensor, shape (N,)
            Observed point differentials.

        Returns
        -------
        Tensor, scalar
            Batch-mean weighted pinball loss.
        """
        y_expanded = y.unsqueeze(1)  # (N, 1)
        residuals = y_expanded - predictions  # (N, Q)

        element_loss = torch.where(
            residuals >= 0,
            self.quantile_levels_t * residuals,
            (self.quantile_levels_t - 1.0) * residuals,
        )  # (N, Q)

        weighted = element_loss * self.weights_t  # (N, Q)
        return weighted.sum(dim=1).mean()


# ---------------------------------------------------------------------------
# Ordering penalty (custom autograd)
# ---------------------------------------------------------------------------


class OrderingPenaltyFunction(torch.autograd.Function):
    """Penalise quantile crossing with explicit +1/-1 gradients.

    For consecutive quantile predictions ``predictions[:, k]`` and
    ``predictions[:, k+1]``, a violation occurs when the lower quantile
    prediction exceeds the upper.  The custom backward assigns:

    * gradient ``+1`` w.r.t. ``predictions[:, k]``   (push it down)
    * gradient ``-1`` w.r.t. ``predictions[:, k+1]`` (push it up)

    for each violated pair.  The optimizer subtracts ``lr * grad``, so the
    lower quantile decreases and the upper quantile increases.
    """

    @staticmethod
    def forward(ctx: Any, predictions: torch.Tensor) -> torch.Tensor:
        diffs = predictions[:, 1:] - predictions[:, :-1]  # (N, Q-1)
        violation_mask = diffs < 0  # (N, Q-1)
        violations = torch.clamp(-diffs, min=0.0)  # (N, Q-1)

        ctx.save_for_backward(violation_mask)
        ctx.shape = predictions.shape

        N = predictions.shape[0]
        return violations.sum() / N

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        (violation_mask,) = ctx.saved_tensors
        N, n_quantiles = ctx.shape

        grad = torch.zeros(
            N, n_quantiles, dtype=grad_output.dtype, device=grad_output.device,
        )
        mask_float = violation_mask.to(grad_output.dtype)  # (N, Q-1)

        # +1 for the lower element in violated pairs (push it down)
        grad[:, :-1] += mask_float
        # -1 for the upper element in violated pairs (push it up)
        grad[:, 1:] -= mask_float

        return (grad * grad_output / N,)


class OrderingPenalty(nn.Module):
    """nn.Module wrapper around :class:`OrderingPenaltyFunction`.

    Parameters
    ----------
    weight : float
        Multiplicative weight for the ordering penalty.
    """

    def __init__(self, weight: float = 0.1) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        if self.weight == 0.0:
            return torch.tensor(0.0, dtype=predictions.dtype, device=predictions.device)
        return self.weight * OrderingPenaltyFunction.apply(predictions)


# ---------------------------------------------------------------------------
# UnconstrainedQuantileMLP
# ---------------------------------------------------------------------------


class UnconstrainedQuantileMLP(nn.Module):
    """Multi-layer perceptron producing unconstrained quantile predictions.

    Architecture: ``[Linear -> GELU -> Dropout] x n_layers`` then
    ``Linear -> n_quantiles``.

    Parameters
    ----------
    input_dim : int
        Number of input features (after imputation / indicator expansion).
    hidden_dims : tuple[int, ...]
        Width of each hidden layer.
    dropout : float
        Dropout probability after each hidden layer.
    n_quantiles : int
        Number of quantile outputs.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32, 16),
        dropout: float = 0.15,
        n_quantiles: int = _N_QUANTILES,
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

        layers.append(nn.Linear(prev_dim, n_quantiles))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (N, input_dim)

        Returns
        -------
        Tensor, shape (N, n_quantiles)
            Predicted point-differential values at each target quantile.
        """
        return self.network(x)


# ---------------------------------------------------------------------------
# Win probability conversion
# ---------------------------------------------------------------------------


def quantiles_to_win_prob(
    quantile_predictions: np.ndarray,
    quantile_levels: np.ndarray = _QUANTILE_LEVELS_NP,
) -> np.ndarray:
    """Convert quantile predictions to P(TeamA wins) = P(point_diff > 0).

    Fits a monotone cubic spline (PCHIP) to the predicted quantile function
    and finds where the implied CDF crosses zero via root-finding.

    Parameters
    ----------
    quantile_predictions : ndarray, shape (N, Q)
        Predicted point-differential values at each quantile level.
    quantile_levels : ndarray, shape (Q,)
        The quantile levels corresponding to each column.

    Returns
    -------
    ndarray, shape (N,)
        Win probabilities clipped to [WIN_PROB_FLOOR, WIN_PROB_CEIL].
    """
    N = quantile_predictions.shape[0]
    probs = np.empty(N, dtype=np.float64)

    q_lo = quantile_levels[0]   # 0.10
    q_hi = quantile_levels[-1]  # 0.90

    for i in range(N):
        q_vals = quantile_predictions[i]  # (Q,)

        # Edge cases: entire visible distribution on one side of zero
        if q_vals[0] > 0:
            # 10th percentile > 0 → almost certain A wins
            probs[i] = _WIN_PROB_CEIL
            continue
        if q_vals[-1] < 0:
            # 90th percentile < 0 → almost certain B wins
            probs[i] = _WIN_PROB_FLOOR
            continue

        # Fit inverse CDF: quantile_level -> point_diff_value
        # PCHIP guarantees monotonicity between knots
        inv_cdf = PchipInterpolator(quantile_levels, q_vals)

        # Find p* such that inv_cdf(p*) = 0  =>  CDF(0) = p*
        try:
            cdf_at_zero = brentq(inv_cdf, float(q_lo), float(q_hi))
        except ValueError:
            # Fallback: if root-finding fails, use linear interpolation
            cdf_at_zero = float(np.interp(0.0, q_vals, quantile_levels))

        # P(A wins) = P(point_diff > 0) = 1 - CDF(0)
        probs[i] = 1.0 - cdf_at_zero

    return np.clip(probs, _WIN_PROB_FLOOR, _WIN_PROB_CEIL)


def quantiles_to_median_prediction(
    quantile_predictions: np.ndarray,
) -> np.ndarray:
    """Extract the median (q=0.50) prediction for point-differential analytics.

    Parameters
    ----------
    quantile_predictions : ndarray, shape (N, Q)

    Returns
    -------
    ndarray, shape (N,)
        Median point-differential predictions (column index 3 = q=0.50).
    """
    return quantile_predictions[:, 3]
