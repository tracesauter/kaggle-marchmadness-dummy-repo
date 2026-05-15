"""Hessian Frobenius Norm Penalty via Hutchinson Estimator.

Curvature regularization for deep learning models, analogous to the
integrated squared second derivative penalty in smoothing splines.

Instead of regularizing model weights (L2/dropout/weight decay), this
module regularizes the *functional form* learned by the model by penalizing
the Frobenius norm of the Hessian of the model output with respect to
intermediate latent features.

The key identity exploited is:

    E_v[||H v||^2] = ||H||_F^2

for v drawn from a Rademacher distribution (random +/-1 with equal
probability).  This allows estimation of the Frobenius norm using only
Hessian-vector products (two backward passes per probe) rather than
materializing the full D x D Hessian.

To allow significant curvature where the data demands it while suppressing
gratuitous wiggliness elsewhere, the penalty is computed as the mean of the
bottom (1 - top_fraction) of per-sample Hessian Frobenius norms.

Usage::

    penalty_fn = HessianFrobeniusPenalty()

    output = model(batch, return_latent=True)
    logits = output["logit"]                    # (B,)
    latent_features = output["latent_features"] # (B, S, D), requires_grad=True

    bce_loss = criterion(logits, targets)
    curv_penalty = penalty_fn(logits, latent_features)
    loss = bce_loss + lambda_curv * curv_penalty
    loss.backward()
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Number of random probe vectors for the Hutchinson estimator.
# Each probe requires one additional backward pass through the attention
# blocks and prediction head.  More probes reduce estimator variance at the
# cost of compute.  2 is a practical default; change here to re-run with a
# different value.
_N_HESSIAN_PROBES: int = 2


# ---------------------------------------------------------------------------
# HessianFrobeniusPenalty
# ---------------------------------------------------------------------------


class HessianFrobeniusPenalty(nn.Module):
    """Approximate Hessian Frobenius norm penalty using Hutchinson estimation.

    Computes an unbiased estimate of ``||H_i||_F`` for each sample *i* in a
    batch, where ``H_i = d^2 f_i / d z_i^2`` is the Hessian of the scalar
    model output ``f_i`` with respect to intermediate latent features ``z_i``.

    The penalty returned is the mean Frobenius norm over the bottom
    ``(1 - top_fraction)`` of samples (sorted ascending).  Excluding the top
    fraction allows the model to maintain sharp nonlinearity where the data
    requires it, while penalizing curvature everywhere else.

    Parameters
    ----------
    top_fraction:
        Fraction of samples (by Hessian norm) to exclude from the penalty.
        Must be in ``[0, 1)``.  Default ``0.1`` excludes the top 10%.
    eps:
        Small constant added inside ``sqrt`` for numerical stability.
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

    def forward(self, logits: Tensor, latent_features: Tensor) -> Tensor:
        """Compute the trimmed-mean Hessian Frobenius norm penalty.

        Parameters
        ----------
        logits:
            Model output before sigmoid, shape ``(B,)`` or ``(B, 1)``.
            Must be connected to ``latent_features`` in the computation graph.
        latent_features:
            Intermediate latent representations with ``requires_grad=True``,
            shape ``(B, ...)``.  Typically the stacked group embeddings
            before the attention blocks, shape ``(B, seq_len, emb_dim)``.
            Must be an ancestor of ``logits`` in the computation graph (i.e.
            ``logits`` was computed from ``latent_features`` through
            differentiable operations).

        Returns
        -------
        Scalar tensor: mean Frobenius norm over the bottom
        ``(1 - top_fraction)`` of samples.
        """
        if not latent_features.requires_grad:
            raise RuntimeError(
                "latent_features must have requires_grad=True and be part of "
                "the computation graph.  Ensure that the tensor returned by "
                "model.forward() is the same object that enters the attention "
                "blocks (no .detach() or in-place ops in between)."
            )

        # Flatten logits to (B,).
        if logits.dim() == 2:
            logits = logits.squeeze(-1)
        batch_size = logits.shape[0]

        # Step 1: Compute gradient of logits w.r.t. latent_features.
        # g_i = df_i / dz_i.  Using logits.sum() as the scalar root; per-
        # sample gradients are independent because f_i depends only on z_i.
        (grad_z,) = torch.autograd.grad(
            outputs=logits.sum(),
            inputs=latent_features,
            create_graph=True,
            retain_graph=True,
        )  # shape matches latent_features, e.g. (B, S, D)

        # Step 2: Hutchinson estimation of ||H_i||_F^2 per sample.
        # Sum dimensions to reduce per-sample: all dims except batch (dim 0).
        reduce_dims = tuple(range(1, grad_z.dim()))
        frob_sq_accum = torch.zeros(batch_size, device=logits.device)

        for _ in range(_N_HESSIAN_PROBES):
            # Rademacher probe: random +/-1 with equal probability.
            v = (
                torch.randint(
                    0, 2, latent_features.shape,
                    device=latent_features.device, dtype=torch.float32,
                ) * 2 - 1
            )

            # Hessian-vector product: H_i v_i = d/dz_i (g_i . v_i).
            gv_scalar = (grad_z * v).sum()
            (hv,) = torch.autograd.grad(
                outputs=gv_scalar,
                inputs=latent_features,
                create_graph=True,
                retain_graph=True,
            )  # shape matches latent_features

            # ||H_i v_i||^2 per sample — unbiased estimate of ||H_i||_F^2.
            frob_sq_accum = frob_sq_accum + (hv * hv).sum(dim=reduce_dims)

        # Average over probes.
        frob_sq_per_sample = frob_sq_accum / _N_HESSIAN_PROBES  # (B,)

        # Clamp extreme squared norms to prevent NaN from third-order
        # gradients during loss.backward().  The threshold (1e6, i.e.
        # Frobenius norm ≈ 1000) is orders of magnitude above normal
        # curvature values, so this only activates on pathological batches
        # and does not suppress regularization under normal conditions.
        frob_sq_per_sample = torch.clamp(frob_sq_per_sample, max=1e6)

        # Convert to Frobenius norms (not squared) for trimming.
        frob_norms = torch.sqrt(frob_sq_per_sample + self.eps)  # (B,)

        # Step 3: Sort ascending and keep bottom (1 - top_fraction).
        # torch.sort is differentiable — gradients flow through sorted
        # elements to their original positions.
        n_keep = max(1, int(batch_size * (1.0 - self.top_fraction)))
        sorted_norms, _ = torch.sort(frob_norms)
        trimmed_norms = sorted_norms[:n_keep]

        return trimmed_norms.mean()

    def extra_repr(self) -> str:
        return (
            f"n_probes={_N_HESSIAN_PROBES}, "
            f"top_fraction={self.top_fraction}"
        )
