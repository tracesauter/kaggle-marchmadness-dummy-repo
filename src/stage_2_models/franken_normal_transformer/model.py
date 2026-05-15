"""Franken-Normal Tabular Transformer for Stage 2 tournament prediction.

Architecture:
    1. Per-group MLPs compress semantically grouped features into fixed-size
       embeddings (``embedding_dim``).
    2. Gender receives a learned categorical embedding.
    3. A learned [CLS] token is prepended, forming a length-5 sequence.
    4. Self-attention blocks process the sequence.
    5. The final [CLS] representation passes through a prediction head
       to produce (mu, log_sigma_u, log_sigma_d) defining a Franken-Normal
       distribution over point differential.

Loss:
    Composite quantile (pinball) loss on {0.10, 0.25, 0.50, 0.75, 0.90}
    through the Franken-Normal inverse CDF, plus L1+L2 weight regularization
    and a Hessian Frobenius norm curvature penalty on numeric inputs.

Classes
-------
MultiHeadAttention
    Fused-QKV scaled dot-product attention with DropKey and post-softmax
    renormalization.
AttentionBlock
    Post-norm transformer block: MHA + Add&Norm + FFN + Add&Norm.
FeatureGroupMLP
    Small MLP compressing a feature group to ``embedding_dim``.
QuantilePenaltyFunction
    Custom autograd function implementing pinball loss through the
    Franken-Normal inverse CDF with analytical backward.
QuantileLoss
    nn.Module wrapper for a single quantile.
CompositeQuantileLoss
    Sums multiple QuantileLoss instances.
L1L2Regularization
    L1 + L2 penalties on model weights with per-group lambda support.
HessianFrobeniusPenalty
    Hutchinson estimator of the trimmed-mean Hessian Frobenius norm.
FrankenNormalTransformer
    Main model class.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm as scipy_norm
from torch import Tensor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_Z_CLIP: float = 10.0
_EPSILON: float = 1e-8
_N_HESSIAN_PROBES: int = 2


# ---------------------------------------------------------------------------
# Win probability (differentiable, PyTorch + NumPy)
# ---------------------------------------------------------------------------


def franken_normal_win_prob(
    mu: Tensor,
    log_sigma_u: Tensor,
    log_sigma_d: Tensor,
) -> Tensor:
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
# Multi-Head Attention
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Parameters
    ----------
    d_model : int
        Latent (embedding) dimension.
    n_heads : int
        Number of parallel attention heads. Must divide ``d_model``.
    dropout : float
        Post-softmax attention dropout probability.
    drop_key : float
        Pre-softmax DropKey probability (Li et al., 2022).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        drop_key: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = math.sqrt(self.d_head)
        self.dropout_p = dropout
        self.drop_key_p = drop_key

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x: Tensor) -> Tensor:
        """Self-attention: ``(B, S, D) -> (B, S, D)``."""
        B, S, _ = x.shape

        q, k, v = self._project_qkv(x)
        attn_out = self._scaled_dot_product_attention(q, k, v)

        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(B, S, self.d_model)
        )
        return self.out_proj(attn_out)

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, S, _ = x.shape
        qkv = self.qkv_proj(x).view(B, S, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, d_head)
        return qkv.unbind(dim=0)

    def _scaled_dot_product_attention(
        self, q: Tensor, k: Tensor, v: Tensor,
    ) -> Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if self.drop_key_p > 0.0 and self.training:
            scores = self._apply_drop_key(scores)

        weights = F.softmax(scores, dim=-1)

        if self.attn_dropout is not None:
            weights = self.attn_dropout(weights)
            if self.training:
                weights = self._renormalize(weights)

        return torch.matmul(weights, v)

    def _apply_drop_key(self, scores: Tensor) -> Tensor:
        drop_mask = torch.bernoulli(
            torch.full_like(scores, self.drop_key_p)
        ).bool()

        # Ensure at least one key survives per query.
        all_dropped = drop_mask.all(dim=-1)
        if all_dropped.any():
            flat_idx = all_dropped.nonzero(as_tuple=False)
            S_k = scores.shape[-1]
            restore_keys = torch.randint(
                S_k, (flat_idx.shape[0],), device=scores.device,
            )
            idx_tuple = tuple(flat_idx[:, i] for i in range(flat_idx.shape[1]))
            drop_mask[(*idx_tuple, restore_keys)] = False

        return scores.masked_fill(drop_mask, float("-inf"))

    @staticmethod
    def _renormalize(weights: Tensor, eps: float = 1e-12) -> Tensor:
        return weights / (weights.sum(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Attention Block
# ---------------------------------------------------------------------------


class AttentionBlock(nn.Module):
    """Post-norm transformer block: MHA + Add&Norm + FFN + Add&Norm.

    Parameters
    ----------
    embedding_dim : int
        Model latent dimension.
    n_heads : int
        Number of attention heads.
    ffn_hidden : int
        Hidden dimension of the position-wise FFN.
    dropout : float
        Dropout probability for residual connections and FFN.
    drop_key : float
        Pre-softmax DropKey probability.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float,
        drop_key: float = 0.05,
    ) -> None:
        super().__init__()
        self.mha = MultiHeadAttention(
            d_model=embedding_dim,
            n_heads=n_heads,
            dropout=dropout,
            drop_key=drop_key,
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, embedding_dim),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, S, D) -> (B, S, D)``."""
        x = self.norm1(x + self.dropout1(self.mha(x)))
        x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


# ---------------------------------------------------------------------------
# Feature Group MLP
# ---------------------------------------------------------------------------


class FeatureGroupMLP(nn.Module):
    """Small MLP compressing a feature group to ``embedding_dim``.

    Architecture::

        Linear(input_dim, 2 * embedding_dim) -> GELU -> [Dropout]
        -> Linear(2 * embedding_dim, embedding_dim) -> GELU
        -> Linear(embedding_dim, embedding_dim)

    Parameters
    ----------
    input_dim : int
        Number of input features for this group.
    embedding_dim : int
        Output embedding dimension.
    dropout : float
        Dropout probability after the first GELU (use > 0 for groups with
        imputed values).
    """

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, 2 * embedding_dim),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, input_dim) -> (B, embedding_dim)``."""
        return self.net(x)


# ---------------------------------------------------------------------------
# Custom autograd: quantile (pinball) penalty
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
        mu: Tensor,
        log_sigma_u: Tensor,
        log_sigma_d: Tensor,
        y: Tensor,
        quantile_value: float,
        ppf_at_quantile: float,
    ) -> Tensor:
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

        ctx.save_for_backward(residual, sigma)
        ctx.quantile_value = quantile_value
        ctx.ppf_at_quantile = ppf_at_quantile
        ctx.uses_sigma_d = uses_sigma_d
        ctx.batch_size = mu.shape[0]

        return element_loss.mean()

    @staticmethod
    def backward(
        ctx: Any, grad_output: Tensor,
    ) -> tuple[Tensor | None, ...]:
        residual, sigma = ctx.saved_tensors
        q = ctx.quantile_value
        ppf = ctx.ppf_at_quantile
        N = ctx.batch_size

        # d(pinball)/d(y_hat):
        #   residual >= 0 -> -q
        #   residual <  0 -> 1 - q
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
            raise ValueError(
                f"quantile_value must be in (0, 1), got {quantile_value}"
            )
        self.quantile_value = quantile_value
        self.ppf_at_quantile: float = float(scipy_norm.ppf(quantile_value))

    def forward(
        self,
        mu: Tensor,
        log_sigma_u: Tensor,
        log_sigma_d: Tensor,
        y: Tensor,
    ) -> Tensor:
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
        Per-quantile weights. If None, equal weighting.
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
        mu: Tensor,
        log_sigma_u: Tensor,
        log_sigma_d: Tensor,
        y: Tensor,
    ) -> Tensor:
        total = torch.tensor(0.0, dtype=mu.dtype, device=mu.device)
        for w, loss_fn in zip(self.weights, self.losses):
            total = total + w * loss_fn(mu, log_sigma_u, log_sigma_d, y)
        return total


# ---------------------------------------------------------------------------
# L1 + L2 regularization on model weights
# ---------------------------------------------------------------------------


class L1L2Regularization(nn.Module):
    """L1 and L2 weight penalties (excludes bias parameters).

    Different parameter groups can receive different regularization strengths
    via ``group_lambdas``, which maps parameter-name substrings to
    ``(l1, l2)`` tuples. Parameters not matching any key receive the
    default lambdas.

    Parameters
    ----------
    model : nn.Module
        The model whose parameters are penalised.
    l1_lambda : float
        Default L1 penalty coefficient.
    l2_lambda : float
        Default L2 penalty coefficient.
    group_lambdas : dict[str, tuple[float, float]] | None
        Mapping from parameter-name substrings to (l1, l2) coefficients.
    """

    def __init__(
        self,
        model: nn.Module,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
        group_lambdas: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__()
        self._model = model
        self._l1_lambda = l1_lambda
        self._l2_lambda = l2_lambda
        self._group_lambdas = group_lambdas or {}

    def _get_lambdas(self, param_name: str) -> tuple[float, float]:
        for substr, lambdas in self._group_lambdas.items():
            if substr in param_name:
                return lambdas
        return self._l1_lambda, self._l2_lambda

    def forward(self) -> Tensor:
        device = next(self._model.parameters()).device
        l1_term = torch.tensor(0.0, device=device)
        l2_term = torch.tensor(0.0, device=device)

        for name, param in self._model.named_parameters():
            if not param.requires_grad or "bias" in name:
                continue
            l1_lam, l2_lam = self._get_lambdas(name)
            if l1_lam > 0.0:
                l1_term = l1_term + l1_lam * param.abs().sum()
            if l2_lam > 0.0:
                l2_term = l2_term + l2_lam * param.pow(2).sum()

        return l1_term + l2_term


# ---------------------------------------------------------------------------
# Hessian Frobenius Norm Penalty (Hutchinson Estimator)
# ---------------------------------------------------------------------------


class HessianFrobeniusPenalty(nn.Module):
    """Approximate Hessian Frobenius norm penalty using Hutchinson estimation.

    Computes an unbiased estimate of ``||H_i||_F`` for each sample *i*,
    where ``H_i = d^2 f_i / d x_i^2`` is the Hessian of a scalar model
    output ``f_i`` with respect to the numeric input features ``x_i``.

    The penalty is the mean Frobenius norm over the bottom
    ``(1 - top_fraction)`` of samples (sorted ascending), allowing the
    model to maintain sharp nonlinearity where data demands it.

    Parameters
    ----------
    top_fraction : float
        Fraction of samples (by Hessian norm) to exclude. Default 0.1.
    eps : float
        Small constant for numerical stability inside sqrt.
    """

    def __init__(
        self,
        top_fraction: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if not 0.0 <= top_fraction < 1.0:
            raise ValueError(
                f"top_fraction must be in [0, 1), got {top_fraction}"
            )
        self.top_fraction = top_fraction
        self.eps = eps

    def forward(self, scalar_output: Tensor, inputs: Tensor) -> Tensor:
        """Compute the trimmed-mean Hessian Frobenius norm penalty.

        Parameters
        ----------
        scalar_output : Tensor, shape (B,)
            Scalar model output (e.g. mu). Must be connected to ``inputs``
            in the computation graph.
        inputs : Tensor, shape (B, D)
            Numeric input features with ``requires_grad=True``.

        Returns
        -------
        Scalar tensor: mean Frobenius norm over bottom (1 - top_fraction)
        of samples.
        """
        if not inputs.requires_grad:
            raise RuntimeError(
                "inputs must have requires_grad=True and be part of "
                "the computation graph."
            )

        if scalar_output.dim() == 2:
            scalar_output = scalar_output.squeeze(-1)
        batch_size = scalar_output.shape[0]

        # Step 1: gradient of output w.r.t. inputs.
        (grad_x,) = torch.autograd.grad(
            outputs=scalar_output.sum(),
            inputs=inputs,
            create_graph=True,
            retain_graph=True,
        )  # (B, D)

        # Step 2: Hutchinson estimation of ||H_i||_F^2.
        reduce_dims = tuple(range(1, grad_x.dim()))
        frob_sq_accum = torch.zeros(batch_size, device=scalar_output.device)

        for _ in range(_N_HESSIAN_PROBES):
            v = (
                torch.randint(
                    0, 2, inputs.shape,
                    device=inputs.device, dtype=torch.float32,
                ) * 2 - 1
            )
            gv_scalar = (grad_x * v).sum()
            (hv,) = torch.autograd.grad(
                outputs=gv_scalar,
                inputs=inputs,
                create_graph=True,
                retain_graph=True,
            )
            frob_sq_accum = frob_sq_accum + (hv * hv).sum(dim=reduce_dims)

        frob_sq_per_sample = frob_sq_accum / _N_HESSIAN_PROBES
        frob_sq_per_sample = torch.clamp(frob_sq_per_sample, max=1e6)

        # Step 3: sort, trim, mean.
        frob_norms = torch.sqrt(frob_sq_per_sample + self.eps)
        n_keep = max(1, int(batch_size * (1.0 - self.top_fraction)))
        sorted_norms, _ = torch.sort(frob_norms)
        trimmed_norms = sorted_norms[:n_keep]

        return trimmed_norms.mean()


# ---------------------------------------------------------------------------
# Main model: FrankenNormalTransformer
# ---------------------------------------------------------------------------


class FrankenNormalTransformer(nn.Module):
    """Grouped-feature transformer producing Franken-Normal parameters.

    Compresses 3 numeric feature groups into ``embedding_dim``-sized vectors
    via per-group MLPs, adds a gender embedding and a [CLS] token, applies
    self-attention, and predicts (mu, log_sigma_u, log_sigma_d) from the
    final [CLS] representation.

    Feature groups (see dataset.py for column assignments):
        Group 2: Matchup Strength Signals (11 inputs: 10 raw + 1 NaN ind)
        Group 3: Season Performance (10 inputs)
        Group 4: Point Diff Predictions (4 inputs: 3 raw + 1 NaN ind)

    Parameters
    ----------
    embedding_dim : int
        Latent dimension for all group embeddings and attention.
    n_heads : int
        Number of attention heads.
    n_attention_blocks : int
        Number of distinct attention blocks.
    dropout : float
        Dropout probability used throughout.
    drop_key : float
        Pre-softmax DropKey probability.
    """

    # Group input dimensions (including NaN indicators where applicable).
    _GROUP2_DIM: int = 11   # 10 raw + 1 NaN indicator (diff_pom_rank)
    _GROUP3_DIM: int = 10   # 10 raw features
    _GROUP4_DIM: int = 4    # 3 raw + 1 NaN indicator (tree_pred_point_diff)

    # Column slicing boundaries within the numeric_features tensor.
    _G2_START: int = 0
    _G2_END: int = 11
    _G3_START: int = 11
    _G3_END: int = 21
    _G4_START: int = 21
    _G4_END: int = 25

    def __init__(
        self,
        embedding_dim: int = 16,
        n_heads: int = 2,
        n_attention_blocks: int = 2,
        dropout: float = 0.1,
        drop_key: float = 0.05,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

        # Categorical embedding (Group 1: gender).
        self.gender_emb = nn.Embedding(2, embedding_dim)

        # Per-group MLPs (Groups 2-4).
        self.group2_mlp = FeatureGroupMLP(self._GROUP2_DIM, embedding_dim)
        self.group3_mlp = FeatureGroupMLP(self._GROUP3_DIM, embedding_dim)
        self.group4_mlp = FeatureGroupMLP(
            self._GROUP4_DIM, embedding_dim, dropout=dropout,
        )

        # Learned NaN embedding for Group 4 (initialized to zeros).
        self.group4_nan_embedding = nn.Parameter(torch.zeros(embedding_dim))

        # [CLS] token (initialized from N(0, 0.02)).
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim) * 0.02)

        # Attention blocks (distinct, not weight-shared).
        ffn_hidden = 4 * embedding_dim
        self.attention_blocks = nn.ModuleList([
            AttentionBlock(
                embedding_dim, n_heads, ffn_hidden, dropout, drop_key,
            )
            for _ in range(n_attention_blocks)
        ])

        # Prediction head: CLS -> (mu, log_sigma_u, log_sigma_d).
        self.pred_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 3),
        )

        self._init_weights()

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        batch: dict[str, Tensor],
        return_numeric_inputs: bool = False,
    ) -> dict[str, Tensor | None]:
        """Forward pass producing Franken-Normal distribution parameters.

        Parameters
        ----------
        batch : dict
            Keys: ``gender`` (B,) LongTensor, ``numeric_features`` (B, 25)
            FloatTensor, ``group4_use_nan`` (B,) BoolTensor.
        return_numeric_inputs : bool
            If True, clone numeric_features with requires_grad for Hessian
            penalty computation.

        Returns
        -------
        dict with keys ``mu``, ``log_sigma_u``, ``log_sigma_d`` (each (B,)),
        and ``numeric_inputs`` ((B, 25) with grad or None).
        """
        B = batch["gender"].shape[0]

        # Prepare numeric inputs for potential Hessian computation.
        numeric_features = batch["numeric_features"]
        if return_numeric_inputs:
            numeric_inputs = numeric_features.clone().requires_grad_(True)
        else:
            numeric_inputs = numeric_features

        # Slice groups from the numeric tensor.
        g2 = numeric_inputs[:, self._G2_START:self._G2_END]
        g3 = numeric_inputs[:, self._G3_START:self._G3_END]
        g4_raw = numeric_inputs[:, self._G4_START:self._G4_END]

        # Categorical embedding.
        emb_gender = self.gender_emb(batch["gender"])  # (B, D)

        # Group MLPs.
        emb_g2 = self.group2_mlp(g2)   # (B, D)
        emb_g3 = self.group3_mlp(g3)   # (B, D)

        # Group 4 with NaN embedding fallback.
        emb_g4 = self._apply_nan_group(
            g4_raw, batch["group4_use_nan"],
            self.group4_mlp, self.group4_nan_embedding,
        )  # (B, D)

        # Assemble sequence: [CLS, Gender, G2, G3, G4].
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        seq = torch.stack(
            [emb_gender, emb_g2, emb_g3, emb_g4], dim=1,
        )  # (B, 4, D)
        seq = torch.cat([cls, seq], dim=1)  # (B, 5, D)

        # Self-attention blocks.
        for block in self.attention_blocks:
            seq = block(seq)

        # Extract [CLS] and predict distribution parameters.
        cls_out = seq[:, 0, :]  # (B, D)
        params = self.pred_head(cls_out)  # (B, 3)

        return {
            "mu": params[:, 0],
            "log_sigma_u": params[:, 1],
            "log_sigma_d": params[:, 2],
            "numeric_inputs": numeric_inputs if return_numeric_inputs else None,
        }

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _apply_nan_group(
        self,
        features: Tensor,
        use_nan_mask: Tensor,
        mlp: FeatureGroupMLP,
        nan_emb: Tensor,
    ) -> Tensor:
        """Route samples through MLP or NaN embedding based on mask."""
        B = features.shape[0]
        result = torch.empty(
            B, self.embedding_dim, device=features.device, dtype=features.dtype,
        )

        has_data = ~use_nan_mask
        if has_data.any():
            result[has_data] = mlp(features[has_data])
        if use_nan_mask.any():
            n_nan = int(use_nan_mask.sum().item())
            result[use_nan_mask] = nan_emb.unsqueeze(0).expand(n_nan, -1)

        return result

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
