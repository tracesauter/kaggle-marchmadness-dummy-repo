"""Fuzzy Classifier MLP for Stage 2 tournament win-probability prediction.

Produces 4 independently-sigmoided outputs representing redundant probability
views of a game outcome:
  - P(team A wins)
  - P(team A does NOT win)
  - P(team B wins)
  - P(team B does NOT win)

The degree of internal consistency among these outputs signals model confidence.
Trained with binary cross-entropy on each output plus a custom penalty for
confident wrong agreement between paired outputs.

Classes
-------
ConfidentWrongPenalty
    Custom autograd function penalising paired outputs that agree and
    confidently misclassify the outcome.
FuzzyClassifierLoss
    Composite loss: 4 BCE terms + penalty_weight * confident-wrong penalties.
FuzzyClassifierMLP
    Multi-layer perceptron producing 4 sigmoided outputs.

Functions
---------
closest_doubly_stochastic_2x2
    Projects a 2x2 matrix onto the nearest doubly stochastic matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.stage_2_models.franken_normal_mlp.model import L1L2Regularization  # noqa: F401


# ---------------------------------------------------------------------------
# Custom autograd function: confident wrong agreement penalty
# ---------------------------------------------------------------------------


class ConfidentWrongPenalty(torch.autograd.Function):
    """Penalise paired outputs that agree and confidently misclassify.

    Given p_pos = P(event) and p_neg = P(NOT event), the pair "agrees" when
    p_pos and p_neg are on opposite sides of 0.5 w.r.t. the event (i.e. one
    says >50% chance of the event, and the other says <50% chance of NOT the
    event, which also implies >50% chance of the event).

    If the pair agrees AND both are wrong (the confident one misclassifies),
    the penalty equals the value of the output that exceeds 0.5, with gradient
    +1 w.r.t. that output and 0 w.r.t. all others.
    """

    @staticmethod
    def forward(
        ctx: Any,
        p_pos: torch.Tensor,
        p_neg: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        # "Agree" means p_pos and p_neg imply the same classification.
        # p_pos > 0.5 says "event happens", p_neg < 0.5 says "NOT event
        # doesn't happen" = "event happens".  So agreement is:
        #   (p_pos > 0.5 AND p_neg < 0.5) OR (p_pos < 0.5 AND p_neg > 0.5)
        agree = (p_pos > 0.5) != (p_neg > 0.5)

        # When they agree, the "confident prediction" is:
        #   If p_pos > 0.5: both predict event happens
        #   If p_pos < 0.5: both predict event does NOT happen
        predicts_event = p_pos > 0.5

        # "Both wrong" means their shared prediction disagrees with target.
        #   predicts_event=True  AND target=0 → wrong
        #   predicts_event=False AND target=1 → wrong
        both_wrong = predicts_event != (target > 0.5)

        # Penalty is active only when agree AND both_wrong.
        active = agree & both_wrong

        # The "confident" output is the one > 0.5.
        # When predicts_event=True: p_pos > 0.5 is the confident one.
        # When predicts_event=False: p_neg > 0.5 is the confident one.
        p_pos_is_confident = predicts_event  # True when p_pos > 0.5

        # Penalty value = the confident output's value (when active, else 0).
        penalty = torch.where(
            active & p_pos_is_confident,
            p_pos,
            torch.where(
                active & ~p_pos_is_confident,
                p_neg,
                torch.zeros_like(p_pos),
            ),
        )

        # Save masks for backward.
        ctx.save_for_backward(
            active.to(torch.bool),
            p_pos_is_confident.to(torch.bool),
        )
        ctx.batch_size = p_pos.shape[0]

        return penalty.mean()

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        active, p_pos_is_confident = ctx.saved_tensors
        N = ctx.batch_size

        scale = grad_output / N

        # Gradient is +1 for the confident output when active, 0 otherwise.
        grad_p_pos = torch.where(
            active & p_pos_is_confident,
            scale * torch.ones(N, dtype=grad_output.dtype, device=grad_output.device),
            torch.zeros(N, dtype=grad_output.dtype, device=grad_output.device),
        )
        grad_p_neg = torch.where(
            active & ~p_pos_is_confident,
            scale * torch.ones(N, dtype=grad_output.dtype, device=grad_output.device),
            torch.zeros(N, dtype=grad_output.dtype, device=grad_output.device),
        )

        return grad_p_pos, grad_p_neg, None


# ---------------------------------------------------------------------------
# FuzzyClassifierLoss
# ---------------------------------------------------------------------------


class FuzzyClassifierLoss(nn.Module):
    """Composite loss: 4 BCE terms + confident-wrong agreement penalties.

    Parameters
    ----------
    penalty_weight : float
        Coefficient on the confident-wrong penalty terms.
    """

    def __init__(self, penalty_weight: float = 1.0) -> None:
        super().__init__()
        self.penalty_weight = penalty_weight

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        p_a_wins = outputs["p_a_wins"]
        p_a_not_wins = outputs["p_a_not_wins"]
        p_b_wins = outputs["p_b_wins"]
        p_b_not_wins = outputs["p_b_not_wins"]

        target_a = target
        target_b = 1.0 - target

        # 4 independent BCE terms.
        bce_a_wins = F.binary_cross_entropy(p_a_wins, target_a)
        bce_a_not_wins = F.binary_cross_entropy(p_a_not_wins, target_b)
        bce_b_wins = F.binary_cross_entropy(p_b_wins, target_b)
        bce_b_not_wins = F.binary_cross_entropy(p_b_not_wins, target_a)

        bce_total = (bce_a_wins + bce_a_not_wins + bce_b_wins + bce_b_not_wins) / 4.0

        # Confident-wrong penalties for each team pair.
        penalty_a = ConfidentWrongPenalty.apply(p_a_wins, p_a_not_wins, target_a)
        penalty_b = ConfidentWrongPenalty.apply(p_b_wins, p_b_not_wins, target_b)

        penalty_total = (penalty_a + penalty_b) / 2.0

        return bce_total + self.penalty_weight * penalty_total


# ---------------------------------------------------------------------------
# FuzzyClassifierMLP
# ---------------------------------------------------------------------------


class FuzzyClassifierMLP(nn.Module):
    """Multi-layer perceptron producing 4 independently-sigmoided outputs.

    Architecture: ``[Linear -> GELU -> Dropout] x n_layers`` then
    ``Linear -> 4 -> sigmoid``.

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

        layers.append(nn.Linear(prev_dim, 4))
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
        dict with keys ``p_a_wins``, ``p_a_not_wins``, ``p_b_wins``,
        ``p_b_not_wins``, each shape (N,) and in (0, 1).
        """
        out = self.network(x)
        probs = torch.sigmoid(out)
        return {
            "p_a_wins": probs[:, 0],
            "p_a_not_wins": probs[:, 1],
            "p_b_wins": probs[:, 2],
            "p_b_not_wins": probs[:, 3],
        }


# ---------------------------------------------------------------------------
# Doubly stochastic projection (numpy, inference only)
# ---------------------------------------------------------------------------


def closest_doubly_stochastic_2x2(P: np.ndarray) -> np.ndarray:
    """Project a 2x2 matrix onto the nearest doubly stochastic matrix.

    Parameters
    ----------
    P : ndarray, shape (2, 2)

    Returns
    -------
    ndarray, shape (2, 2)
        Doubly stochastic matrix ``[[a, 1-a], [1-a, a]]``.
    """
    a = (2.0 + P[0, 0] - P[0, 1] - P[1, 0] + P[1, 1]) / 4.0
    a = np.clip(a, 0.0, 1.0)
    return np.array([[a, 1.0 - a], [1.0 - a, a]])
