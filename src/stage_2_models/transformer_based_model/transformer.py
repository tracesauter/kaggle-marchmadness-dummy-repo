"""
Multi-Head Scaled Dot-Product Attention

Implements the standard mechanism from Vaswani et al. (2017) with support for:
  - Configurable latent (embedding) dimension and number of heads
  - Additive attention masks (e.g. causal, padding)
  - Post-softmax attention dropout with exact simplex renormalization
  - Pre-softmax DropKey regularization (Li et al., 2022)
  - Both regularizers can be used independently or combined
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Args:
        d_model:    Latent (embedding) dimension of the model.
        n_heads:    Number of parallel attention heads. Must divide d_model.
        dropout:    Post-softmax attention dropout probability. Set to 0.0
                    to disable. When active, surviving weights are
                    renormalized to sum to exactly 1 along the key dimension.
        drop_key:   Pre-softmax DropKey probability (Li et al., 2022).
                    Set to 0.0 to disable. Masked logits are set to -inf
                    before softmax, so surviving weights naturally sum to 1.
        bias:       Whether linear projections include a bias term.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        drop_key: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self._validate_prob("dropout", dropout)
        self._validate_prob("drop_key", drop_key)

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = math.sqrt(self.d_head)

        self.dropout_p = dropout
        self.drop_key_p = drop_key

        # Fused QKV projection: one matmul is faster than three.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        # Only instantiate the dropout module when actually needed.
        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    # --------------------------------------------------------------------- #
    #  Forward
    # --------------------------------------------------------------------- #

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Self-attention forward pass.

        Args:
            x:    Input tensor of shape ``(B, S, D)``.
            mask: Optional broadcastable additive mask.  Positions to ignore
                  should hold ``-inf``; attended positions should be ``0``.
                  Typical shapes: ``(1, 1, S, S)`` for causal masking,
                  ``(B, 1, 1, S)`` for padding masking.

        Returns:
            Output tensor of shape ``(B, S, D)``.
        """
        B, S, _ = x.shape

        q, k, v = self._project_qkv(x)
        attn_output = self._scaled_dot_product_attention(q, k, v, mask)

        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(B, S, self.d_model)
        )
        return self.out_proj(attn_output)

    # --------------------------------------------------------------------- #
    #  Internal helpers
    # --------------------------------------------------------------------- #

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Fused QKV projection followed by head-split reshape."""
        B, S, _ = x.shape
        qkv = self.qkv_proj(x).view(B, S, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, S, d_head)
        return qkv.unbind(dim=0)

    def _scaled_dot_product_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None,
    ) -> Tensor:
        """Compute attention, applying DropKey and/or dropout as configured.

        Returns:
            Tensor of shape ``(B, n_heads, S_q, d_head)``.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores + mask

        if self.drop_key_p > 0.0 and self.training:
            scores = self._apply_drop_key(scores)

        weights = F.softmax(scores, dim=-1)

        if self.attn_dropout is not None:
            weights = self.attn_dropout(weights)
            if self.training:
                weights = self._renormalize(weights)

        return torch.matmul(weights, v)

    def _apply_drop_key(self, scores: Tensor) -> Tensor:
        """DropKey: stochastically mask logits to -inf before softmax.

        Safety: with short sequences, there is a non-negligible probability
        that all keys are dropped for a given query, producing NaN in softmax.
        When this occurs, we randomly undrop one key position per affected
        query to guarantee at least one finite logit survives.
        """
        drop_mask = torch.bernoulli(
            torch.full_like(scores, self.drop_key_p)
        ).bool()

        # Ensure at least one key survives per query position.
        all_dropped = drop_mask.all(dim=-1)  # (..., S_q)
        if all_dropped.any():
            # For each all-dropped query, randomly undrop one key.
            flat_idx = all_dropped.nonzero(as_tuple=False)  # (N, ndim-1)
            S_k = scores.shape[-1]
            restore_keys = torch.randint(
                S_k, (flat_idx.shape[0],), device=scores.device,
            )
            idx_tuple = tuple(flat_idx[:, i] for i in range(flat_idx.shape[1]))
            drop_mask[(*idx_tuple, restore_keys)] = False

        return scores.masked_fill(drop_mask, float("-inf"))

    @staticmethod
    def _renormalize(weights: Tensor, eps: float = 1e-12) -> Tensor:
        """Renormalize attention weights to restore the simplex constraint.

        After dropout zeros out some weights and scales survivors by
        1/(1-p), the row sums deviate from 1.  Dividing by the actual
        row sum is a differentiable operation that:
          - Restores exact sum-to-one per query position.
          - In eval mode is a no-op (sum is already 1, division by 1).
          - Preserves gradient flow (just a pointwise / reduction op).

        The eps guard handles the near-impossible edge case where every
        weight in a row is dropped.
        """
        return weights / (weights.sum(dim=-1, keepdim=True) + eps)

    @staticmethod
    def _validate_prob(name: str, value: float) -> None:
        if not 0.0 <= value < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {value}")

    # --------------------------------------------------------------------- #
    #  Repr
    # --------------------------------------------------------------------- #

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, "
            f"d_head={self.d_head}, dropout={self.dropout_p}, "
            f"drop_key={self.drop_key_p}"
        )
