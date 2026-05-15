"""Transformer-based Stage 2 tournament prediction model.

Architecture:
    1. Per-group MLPs compress semantically grouped features into fixed-size
       embeddings (``embedding_dim``).
    2. Categorical features (gender, round) receive learned embeddings.
    3. A learned [CLS] token is prepended, forming a length-8 sequence.
    4. Two distinct self-attention blocks process the sequence.
    5. The final [CLS] representation passes through a prediction head
       to produce a scalar logit → sigmoid → P(TeamA wins).

See ``feature_groups.txt`` for the full specification.
"""

from __future__ import annotations


import torch
import torch.nn as nn
from torch import Tensor

from src.stage_2_models.transformer_based_model.transformer import (
    MultiHeadAttention,
)


# ---------------------------------------------------------------------------
# Per-group feature MLP
# ---------------------------------------------------------------------------


class FeatureGroupMLP(nn.Module):
    """Small MLP that compresses a feature group to ``embedding_dim``.

    Architecture::

        Linear(input_dim, 2 * embedding_dim)
        GELU
        [Dropout(dropout)]          # only when dropout > 0
        Linear(2 * embedding_dim, embedding_dim)
        GELU
        Linear(embedding_dim, embedding_dim)

    Parameters
    ----------
    input_dim:
        Number of input features for this group.
    embedding_dim:
        Output embedding dimension.
    dropout:
        Dropout probability after the first GELU. Use > 0 for
        sometimes-null groups (6, 7) that include imputed values.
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
        """``(B, input_dim) → (B, embedding_dim)``."""
        return self.net(x)


# ---------------------------------------------------------------------------
# Transformer attention block
# ---------------------------------------------------------------------------


class AttentionBlock(nn.Module):
    """Single transformer block: MHA + Add&Norm + FFN + Add&Norm.

    Uses post-norm residual connections as specified in the architecture doc.

    Parameters
    ----------
    embedding_dim:
        Model latent dimension.
    n_heads:
        Number of attention heads (must divide ``embedding_dim``).
    ffn_hidden:
        Hidden dimension of the position-wise FFN (typically 4 × embedding_dim).
    dropout:
        Dropout probability for residual connections and FFN.
    drop_key:
        Pre-softmax DropKey probability for the attention mechanism.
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
        """``(B, S, D) → (B, S, D)``."""
        x = self.norm1(x + self.dropout1(self.mha(x)))
        x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


# ---------------------------------------------------------------------------
# Differentiable Brier score
# ---------------------------------------------------------------------------


class DifferentiableBrierScore(nn.Module):
    """Differentiable Brier score loss computed from logits.

    Applies sigmoid to raw logits to obtain probabilities, then computes
    the mean squared error between predicted probabilities and binary targets.
    Fully differentiable through the sigmoid function.

    Brier score = mean((sigmoid(logits) - targets)^2)
    """

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute Brier score from logits.

        Parameters
        ----------
        logits:
            Raw model outputs of shape ``(B,)``.
        targets:
            Binary targets of shape ``(B,)`` with values in {0, 1}.

        Returns
        -------
        Scalar tensor — mean Brier score over the batch.
        """
        probs = torch.sigmoid(logits)
        return torch.mean((probs - targets) ** 2)


# ---------------------------------------------------------------------------
# L2 regularization module
# ---------------------------------------------------------------------------


class L2Regularization(nn.Module):
    """Computes L2 penalty on model weights (not biases) as a loss component.

    Different parameter groups can receive different regularization strengths
    via ``group_lambdas``, which maps parameter-name substrings to lambda
    values. Parameters not matching any group key receive ``default_lambda``.

    Parameters
    ----------
    model:
        The model whose parameters are regularized.
    default_lambda:
        Default L2 coefficient for parameters not matched by any group key.
    group_lambdas:
        Mapping from parameter-name substrings to L2 coefficients. Checked
        in insertion order; the first matching key wins.
    """

    def __init__(
        self,
        model: nn.Module,
        default_lambda: float = 0.001,
        group_lambdas: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self._model = model
        self._default_lambda = default_lambda
        self._group_lambdas = group_lambdas or {}

    def _get_lambda(self, param_name: str) -> float:
        """Return the regularization coefficient for a named parameter."""
        for substr, lam in self._group_lambdas.items():
            if substr in param_name:
                return lam
        return self._default_lambda

    def forward(self) -> Tensor:
        """Compute total L2 penalty across all eligible weight parameters."""
        penalty = torch.tensor(0.0, device=next(self._model.parameters()).device)
        for name, param in self._model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name:
                continue
            lam = self._get_lambda(name)
            if lam > 0.0:
                penalty = penalty + lam * param.pow(2).sum()
        return penalty


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class TournamentTransformer(nn.Module):
    """Grouped-feature transformer for tournament outcome prediction.

    Compresses 7 feature groups into ``embedding_dim``-sized vectors via
    per-group MLPs (or learned embeddings for categorical groups), prepends
    a [CLS] token, applies self-attention, and predicts P(TeamA wins) from
    the final [CLS] representation.

    Parameters
    ----------
    embedding_dim:
        Latent dimension for all group embeddings and attention.
    n_heads:
        Number of attention heads.
    n_attention_blocks:
        Number of distinct (not weight-shared) attention blocks.
    dropout:
        Dropout probability used throughout the model.
    drop_key:
        Pre-softmax DropKey probability for the attention mechanism.
    """

    # Group input dimensions (from feature_groups.txt).
    _GROUP3_DIM: int = 16   # 15 raw + 1 derived (scoring_overlap)
    _GROUP4_DIM: int = 12   # 11 raw + 1 derived (A_consistency)
    _GROUP5_DIM: int = 12   # 11 raw + 1 derived (B_consistency)
    _GROUP6_DIM: int = 21   # 14 raw + 7 NaN indicators
    _GROUP7_DIM: int = 18   # 17 raw + 1 NaN indicator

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

        # Categorical embeddings (Groups 1, 2).
        self.gender_emb = nn.Embedding(2, embedding_dim)
        self.round_emb = nn.Embedding(7, embedding_dim)

        # Per-group MLPs (Groups 3-7).
        self.group3_mlp = FeatureGroupMLP(self._GROUP3_DIM, embedding_dim)
        self.team_mlp = FeatureGroupMLP(
            self._GROUP4_DIM, embedding_dim
        )  # shared for Groups 4 & 5
        self.group6_mlp = FeatureGroupMLP(
            self._GROUP6_DIM, embedding_dim, dropout=dropout
        )
        self.group7_mlp = FeatureGroupMLP(
            self._GROUP7_DIM, embedding_dim, dropout=dropout
        )

        # Learned NaN embeddings (initialized to zeros).
        self.group6_nan_embedding = nn.Parameter(torch.zeros(embedding_dim))
        self.group7_nan_embedding = nn.Parameter(torch.zeros(embedding_dim))

        # [CLS] token (initialized from N(0, 0.02)).
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim) * 0.02)

        # Attention blocks (distinct, not weight-shared).
        ffn_hidden = 4 * embedding_dim
        self.attention_blocks = nn.ModuleList([
            AttentionBlock(embedding_dim, n_heads, ffn_hidden, dropout, drop_key)
            for _ in range(n_attention_blocks)
        ])

        # Prediction head.
        self.pred_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
        )

        self._init_weights()

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        batch: dict[str, Tensor],
        return_latent: bool = False,
    ) -> dict[str, Tensor | None]:
        """Predict logits for a batch of matchups.

        Parameters
        ----------
        batch:
            Dictionary with keys: ``gender``, ``round``, ``group3``,
            ``group4``, ``group5``, ``group6``, ``group6_use_nan``,
            ``group7``, ``group7_use_nan``.
        return_latent:
            If ``True``, include the pre-attention group embeddings tensor
            in the output dict under ``"latent_features"``.  Used by the
            Hessian curvature penalty during training.  The returned tensor
            is the same object that enters the attention blocks (no copy),
            so ``torch.autograd.grad`` can differentiate through it.

        Returns
        -------
        Dict with keys:
            ``"logit"``: Tensor of shape ``(B,)`` — raw logits.
            ``"latent_features"``: Tensor of shape ``(B, 8, D)`` when
            ``return_latent=True``, else ``None``.
        """
        B = batch["gender"].shape[0]

        # Categorical embeddings.
        emb_gender = self.gender_emb(batch["gender"])       # (B, D)
        emb_round = self.round_emb(batch["round"])          # (B, D)

        # Always-present group MLPs.
        emb_g3 = self.group3_mlp(batch["group3"])           # (B, D)
        emb_g4 = self.team_mlp(batch["group4"])             # (B, D)
        emb_g5 = self.team_mlp(batch["group5"])             # (B, D)

        # Sometimes-null groups with NaN embedding fallback.
        emb_g6 = self._apply_nan_group(
            batch["group6"], batch["group6_use_nan"],
            self.group6_mlp, self.group6_nan_embedding,
        )
        emb_g7 = self._apply_nan_group(
            batch["group7"], batch["group7_use_nan"],
            self.group7_mlp, self.group7_nan_embedding,
        )

        # Assemble sequence: [CLS, Gender, Round, G3, G4, G5, G6, G7].
        cls = self.cls_token.expand(B, -1, -1)              # (B, 1, D)
        seq = torch.stack(
            [emb_gender, emb_round, emb_g3, emb_g4, emb_g5, emb_g6, emb_g7],
            dim=1,
        )                                                    # (B, 7, D)
        seq = torch.cat([cls, seq], dim=1)                   # (B, 8, D)

        # Capture pre-attention latent features for curvature penalty.
        # seq already has requires_grad=True as a computed tensor from
        # parameters.  No .detach() or in-place ops occur between here
        # and the final logit, so autograd.grad can differentiate through.
        latent_features = seq if return_latent else None

        # Self-attention blocks.
        for block in self.attention_blocks:
            seq = block(seq)

        # Extract [CLS] and predict.
        cls_out = seq[:, 0, :]                               # (B, D)
        logits = self.pred_head(cls_out).squeeze(-1)         # (B,)
        return {"logit": logits, "latent_features": latent_features}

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
        """Route samples through MLP or NaN embedding based on mask.

        Samples where ``use_nan_mask`` is True receive the learned NaN
        embedding; all others pass through the group MLP.
        """
        B = features.shape[0]
        result = torch.empty(B, self.embedding_dim, device=features.device)

        has_data = ~use_nan_mask
        if has_data.any():
            result[has_data] = mlp(features[has_data])
        if use_nan_mask.any():
            n_nan = int(use_nan_mask.sum().item())
            result[use_nan_mask] = nan_emb.unsqueeze(0).expand(n_nan, -1)

        return result

    def _init_weights(self) -> None:
        """Initialize weights: Xavier uniform for Linear, zeros for biases."""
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
