"""
neural_collaborative_filtering_point_differential.py — Stage 1 NCF for point differentials.

This module provides a neural collaborative filtering model that predicts
expected point differentials (team_A score − team_B score) rather than win
probabilities.  It mirrors the architecture of the win-probability NCF
(``neural_collaborative_filtering.py``) with these key differences:

  - **Output transformation**: ``50 * tanh(x)`` mapping to (−50, 50).
  - **Loss function**: Huber loss (δ = 4.0) instead of BCE.
  - **Symmetry**: ``pred(i,j) + pred(j,i) ≈ 0`` (negation, not complement).
  - **Target construction**: Actual score difference averaged across games,
    with a ±4-point home-court adjustment on the focal team's score.

Public API:
    train_neural_cf_point_differential(gender, season, data, ...)
    train_all_neural_cf_point_differential(seasons, data, ...)

Usage:
    from src.models.neural_collaborative_filtering_point_differential import (
        train_neural_cf_point_differential,
    )
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    result = train_neural_cf_point_differential(gender="M", season=2024, data=loader)
    diff = result.predict_matchup(team_a=1181, team_b=1242)
    feats = result.get_prediction_features(team_a=1181, team_b=1242)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

from src.models.neural_collaborative_filtering import (
    CompactFeatureBuilder,
    FeatureBuilderFn,
    RegularizedMLP,
    _TEAM_EMBEDDING_L2_MULTIPLIER,
)
from src.models.tree_ensembles import FeatureBuilder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DIAGONAL_WEIGHT: float = 3.0
_HOME_SCORE_ADJUSTMENT: float = 4.0
_SYMMETRY_LAMBDA: float = 0.1
_HUBER_DELTA: float = 4.0
_OUTPUT_SCALE: float = 50.0
_EMBEDDING_DIMS: list[int] = [2, 3, 4]
_DEFAULT_LR: float = 1e-3
_EARLY_STOPPING_PATIENCE: int = 50
_MAX_EPOCHS: int = 2000
_TRAIN_FRACTION: float = 0.60
_LOG_EVERY: int = 25

_L2_LAMBDA: float = 1.5e-4
_L2_LAMBDA_COMPACT: float = 4e-4
_DETAILED_MIN_SEASON: dict[str, int] = {"M": 2003, "W": 2010}
_MIN_GAMES: int = 3


# ---------------------------------------------------------------------------
# PointDifferentialTargetBuilder
# ---------------------------------------------------------------------------


class PointDifferentialTargetBuilder:
    """Build an n×n target matrix of average point differentials.

    For each game the focal (row) team's score is adjusted for home-court
    advantage before computing the margin:

    * Home team → subtract ``_HOME_SCORE_ADJUSTMENT`` from their score.
    * Away team → add ``_HOME_SCORE_ADJUSTMENT`` to their score.
    * Neutral   → no adjustment.

    The resulting per-game margins are accumulated and averaged per team pair.
    """

    def build(
        self,
        games: pd.DataFrame,
        team_ids: np.ndarray,
        team_to_idx: dict[int, int],
        diagonal_weight: float = _DIAGONAL_WEIGHT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build target matrix, observed mask, and weight matrix.

        Parameters
        ----------
        games:
            Regular-season games with WTeamID, LTeamID, WScore, LScore, WLoc.
        team_ids:
            Sorted array of TeamIDs (defines matrix rows/cols).
        team_to_idx:
            Mapping TeamID → matrix index.
        diagonal_weight:
            Weight assigned to diagonal (self-vs-self) cells.

        Returns
        -------
        target_matrix:
            Shape ``(n, n)``, float64.  ``target[i, j]`` is the average
            home-adjusted point differential (team_i − team_j).
        observed_mask:
            Shape ``(n, n)``, bool.  True where at least one game was played
            (and on the diagonal).
        weight_matrix:
            Shape ``(n, n)``, float64.  Off-diagonal = game count; diagonal =
            ``diagonal_weight``; unobserved = 0.
        """
        n = len(team_ids)
        accum = np.zeros((n, n), dtype=np.float64)
        count = np.zeros((n, n), dtype=np.int32)

        for row in games.itertuples(index=False):
            w_idx = team_to_idx.get(int(row.WTeamID))
            l_idx = team_to_idx.get(int(row.LTeamID))
            if w_idx is None or l_idx is None:
                continue

            w_score = float(row.WScore)
            l_score = float(row.LScore)
            w_loc = str(row.WLoc)

            # Compute home-adjusted margin from winner's perspective.
            if w_loc == "H":
                # Winner is home → subtract adjustment from winner's score.
                # Loser is away  → add adjustment to loser's score.
                w_margin = (w_score - _HOME_SCORE_ADJUSTMENT) - l_score
            elif w_loc == "A":
                # Winner is away → add adjustment to winner's score.
                # Loser is home  → subtract adjustment from loser's score.
                w_margin = (w_score + _HOME_SCORE_ADJUSTMENT) - l_score
            else:
                w_margin = w_score - l_score

            accum[w_idx, l_idx] += w_margin
            accum[l_idx, w_idx] += -w_margin
            count[w_idx, l_idx] += 1
            count[l_idx, w_idx] += 1

        # Average where observed.
        observed = count > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(observed, accum / count, 0.0)

        # Diagonal: team vs self → 0.0 differential.
        for i in range(n):
            target[i, i] = 0.0
            observed[i, i] = True

        # Weight matrix: game count for off-diagonal, diagonal_weight for self.
        weight = count.astype(np.float64)
        for i in range(n):
            weight[i, i] = diagonal_weight

        weight[~observed] = 0.0

        return target, observed, weight


# ---------------------------------------------------------------------------
# NeuralCFPointDiffModel
# ---------------------------------------------------------------------------


class NeuralCFPointDiffModel(nn.Module):
    """Neural collaborative filtering model predicting point differentials.

    Architecture::

        R = MLP_row(team_features)       # (n_teams, k)
        C = MLP_col(team_features)       # (n_teams, k)
        logits = R @ C^T
                 + conf_row_bias + conf_col_bias^T
                 + team_row_bias + team_col_bias^T
        output = 50.0 * tanh(logits)

    Parameters
    ----------
    input_dim:
        Number of observable features per team.
    n_conferences:
        Number of unique conferences (including ``UNKNOWN``).
    n_teams:
        Number of teams.
    embedding_dim:
        Dimensionality of team embeddings (*k*).
    team_conf_indices:
        Integer tensor mapping each team index to its conference index.
    """

    def __init__(
        self,
        input_dim: int,
        n_conferences: int,
        n_teams: int,
        embedding_dim: int,
        team_conf_indices: torch.Tensor,
    ) -> None:
        super().__init__()
        self.mlp_row = RegularizedMLP(input_dim, embedding_dim)
        self.mlp_col = RegularizedMLP(input_dim, embedding_dim)
        self.conf_row_bias = nn.Embedding(n_conferences, 1)
        self.conf_col_bias = nn.Embedding(n_conferences, 1)
        self.team_row_bias = nn.Embedding(n_teams, 1)
        self.team_col_bias = nn.Embedding(n_teams, 1)

        self.register_buffer("team_conf_indices", team_conf_indices)
        self.register_buffer("team_indices", torch.arange(n_teams, dtype=torch.long))

        nn.init.zeros_(self.conf_row_bias.weight)
        nn.init.zeros_(self.conf_col_bias.weight)
        nn.init.zeros_(self.team_row_bias.weight)
        nn.init.zeros_(self.team_col_bias.weight)

        self._features: torch.Tensor | None = None

    def set_features(self, features: torch.Tensor) -> None:
        """Set the team feature tensor used in ``forward()``.

        Parameters
        ----------
        features:
            Shape ``(n_teams, input_dim)``, standardised.
        """
        self._features = features

    def forward(self) -> torch.Tensor:
        """Compute the full n×n point-differential prediction matrix.

        Returns
        -------
        torch.Tensor
            Shape ``(n_teams, n_teams)``, values in ``(-50, 50)``.
        """
        if self._features is None:
            raise RuntimeError("Features not set — call set_features() first.")

        R = self.mlp_row(self._features)  # (n, k)
        C = self.mlp_col(self._features)  # (n, k)
        logits = R @ C.T  # (n, n)

        row_bias = self.conf_row_bias(self.team_conf_indices)  # (n, 1)
        col_bias = self.conf_col_bias(self.team_conf_indices)  # (n, 1)
        team_row_bias = self.team_row_bias(self.team_indices)  # (n, 1)
        team_col_bias = self.team_col_bias(self.team_indices)  # (n, 1)
        logits = logits + row_bias + col_bias.T + team_row_bias + team_col_bias.T

        return _OUTPUT_SCALE * torch.tanh(logits)

    def l2_penalty(self) -> torch.Tensor:
        """L2 penalty over MLP weights and team bias embeddings.

        Returns
        -------
        torch.Tensor
            Scalar penalty.
        """
        team_bias_l2 = (
            self.team_row_bias.weight.pow(2).sum()
            + self.team_col_bias.weight.pow(2).sum()
        )
        return (
            self.mlp_row.l2_weight_penalty()
            + self.mlp_col.l2_weight_penalty()
            + _TEAM_EMBEDDING_L2_MULTIPLIER * team_bias_l2
        )


# ---------------------------------------------------------------------------
# NeuralCFPointDiffResult
# ---------------------------------------------------------------------------


@dataclass
class NeuralCFPointDiffResult:
    """Container for a trained point-differential NCF model's output.

    Attributes
    ----------
    prediction_matrix:
        n×n numpy array — predicted point differential (row − col).
    team_ids:
        Sorted TeamID array; ``team_ids[i]`` is the team at row/col *i*.
    team_to_idx:
        Mapping TeamID → matrix index.
    champion_k:
        Embedding dimension selected by hyperparameter tuning.
    best_epoch:
        Epochs used for the final model.
    val_loss:
        Best validation Huber loss from Phase 1.
    train_loss:
        Training Huber loss from Phase 2.
    train_sign_accuracy:
        Fraction of Phase 1 training games where the predicted sign matched.
    val_sign_accuracy:
        Fraction of Phase 1 validation games where the predicted sign matched.
    gender:
        ``'M'`` or ``'W'``.
    season:
        Season year.
    n_observed_cells:
        Observed off-diagonal cells.
    matrix_sparsity:
        Fraction of off-diagonal cells observed.
    n_input_features:
        Number of features fed to the MLPs.
    feature_names:
        Ordered list of feature column names.
    feature_source:
        ``'detailed'`` or ``'compact'``.
    """

    prediction_matrix: np.ndarray
    team_ids: np.ndarray
    team_to_idx: dict[int, int]
    champion_k: int
    best_epoch: int
    val_loss: float
    train_loss: float
    train_sign_accuracy: float
    val_sign_accuracy: float
    gender: str
    season: int
    n_observed_cells: int
    matrix_sparsity: float
    n_input_features: int
    feature_names: list[str]
    feature_source: str

    def predict_matchup(self, team_a: int, team_b: int) -> float:
        """Return predicted point differential (team_a − team_b)."""
        return float(
            self.prediction_matrix[self.team_to_idx[team_a], self.team_to_idx[team_b]]
        )

    def get_prediction_features(self, team_a: int, team_b: int) -> dict[str, float]:
        """Return point-differential NCF features for a matchup.

        Returns
        -------
        dict with keys:
            - ``ncf_pd_predicted_diff`` — predicted (team_a − team_b)
            - ``ncf_pd_predicted_diff_reverse`` — predicted (team_b − team_a)
            - ``ncf_pd_predicted_diff_avg`` — antisymmetry-enforced average
        """
        diff_ab = self.predict_matchup(team_a, team_b)
        diff_ba = self.predict_matchup(team_b, team_a)
        return {
            "ncf_pd_predicted_diff": diff_ab,
            "ncf_pd_predicted_diff_reverse": diff_ba,
            "ncf_pd_predicted_diff_avg": (diff_ab - diff_ba) / 2.0,
        }


# ---------------------------------------------------------------------------
# _NeuralCFPointDiffTrainingEngine
# ---------------------------------------------------------------------------


class _NeuralCFPointDiffTrainingEngine:
    """Two-phase training protocol for point-differential NCF.

    Phase 1: Temporal split + hyperparameter selection over embedding dims.
    Phase 2: Retrain champion configuration on all regular-season data.

    Parameters
    ----------
    embedding_dims:
        Candidate latent dimensions for Phase 1.
    lr:
        Learning rate for Adam.
    max_epochs:
        Maximum training epochs per configuration.
    patience:
        Early-stopping patience.
    symmetry_lambda:
        Weight of the symmetry penalty.
    l2_lambda:
        Weight of L2 regularisation on MLP weights.
    device:
        PyTorch device string.
    """

    def __init__(
        self,
        embedding_dims: list[int] | None = None,
        lr: float = _DEFAULT_LR,
        max_epochs: int = _MAX_EPOCHS,
        patience: int = _EARLY_STOPPING_PATIENCE,
        symmetry_lambda: float = _SYMMETRY_LAMBDA,
        l2_lambda: float = _L2_LAMBDA,
        device: str = "cpu",
    ) -> None:
        self._embedding_dims = embedding_dims or list(_EMBEDDING_DIMS)
        self._lr = lr
        self._max_epochs = max_epochs
        self._patience = patience
        self._symmetry_lambda = symmetry_lambda
        self._l2_lambda = l2_lambda
        self._device = torch.device(device)

        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None

    # ---- public -----------------------------------------------------------

    def train(
        self,
        games: pd.DataFrame,
        team_ids: np.ndarray,
        team_to_idx: dict[int, int],
        conf_indices: np.ndarray,
        n_conferences: int,
        gender: str,
        season: int,
        build_features_fn: FeatureBuilderFn,
    ) -> NeuralCFPointDiffResult:
        """Execute the full two-phase training protocol."""
        n = len(team_ids)
        builder = PointDifferentialTargetBuilder()
        conf_tensor = torch.tensor(conf_indices, dtype=torch.long, device=self._device)

        # ---- Phase 1: temporal split + hyperparameter selection -----------
        day_nums = games["DayNum"].values
        cutoff = int(np.quantile(day_nums, _TRAIN_FRACTION))
        train_games = games[games["DayNum"] <= cutoff]
        val_games = games[games["DayNum"] > cutoff]

        train_feats_df, feature_names, feature_source = build_features_fn(cutoff)
        train_features_tensor = self._prepare_features(
            team_ids, train_feats_df, feature_names, fit_stats=True
        )
        input_dim = len(feature_names)

        logger.info(
            "Phase 1 — %s/%d: %d train games (DayNum<=%d), %d val games, "
            "%d teams, %d features (%s).",
            gender,
            season,
            len(train_games),
            cutoff,
            len(val_games),
            n,
            input_dim,
            feature_source,
        )

        champion_k, best_epoch, val_loss, train_acc, val_acc = self._phase1_select_k(
            train_games=train_games,
            val_games=val_games,
            team_ids=team_ids,
            team_to_idx=team_to_idx,
            conf_tensor=conf_tensor,
            n_conferences=n_conferences,
            builder=builder,
            features_tensor=train_features_tensor,
            input_dim=input_dim,
        )

        logger.info(
            "Phase 1 result — champion k=%d, best_epoch=%d, val_loss=%.6f.",
            champion_k,
            best_epoch,
            val_loss,
        )

        # ---- Phase 2: retrain on all games --------------------------------
        full_feats_df, _, _ = build_features_fn(None)
        full_features_tensor = self._prepare_features(
            team_ids, full_feats_df, feature_names, fit_stats=True
        )

        full_target, full_mask, full_wt = builder.build(games, team_ids, team_to_idx)
        t_target = torch.tensor(full_target, dtype=torch.float32, device=self._device)
        t_mask = torch.tensor(full_mask, device=self._device)
        t_wt = torch.tensor(full_wt, dtype=torch.float32, device=self._device)

        n_observed = int(full_mask.sum()) - n  # exclude diagonal
        total_off_diag = n * (n - 1)
        sparsity = n_observed / total_off_diag if total_off_diag > 0 else 0.0

        model = NeuralCFPointDiffModel(
            input_dim=input_dim,
            n_conferences=n_conferences,
            n_teams=n,
            embedding_dim=champion_k,
            team_conf_indices=conf_tensor,
        ).to(self._device)
        model.set_features(full_features_tensor)

        logger.info(
            "Phase 2 — retraining with k=%d for %d epochs on %d observed "
            "cells (%d features).",
            champion_k,
            best_epoch,
            n_observed + n,
            input_dim,
        )

        _final_epoch, train_loss, _ = self._train_single_model(
            model=model,
            target=t_target,
            mask=t_mask,
            weights=t_wt,
            val_target=None,
            val_mask=None,
            val_weights=None,
            max_epochs=best_epoch,
            patience=None,
            log_prefix=f"Phase2 {gender}/{season}",
        )

        # ---- extract prediction matrix ------------------------------------
        model.eval()
        with torch.no_grad():
            pred_matrix = model().cpu().numpy()

        return NeuralCFPointDiffResult(
            prediction_matrix=pred_matrix,
            team_ids=team_ids,
            team_to_idx=team_to_idx,
            champion_k=champion_k,
            best_epoch=best_epoch,
            val_loss=val_loss,
            train_loss=train_loss,
            train_sign_accuracy=train_acc,
            val_sign_accuracy=val_acc,
            gender=gender,
            season=season,
            n_observed_cells=n_observed,
            matrix_sparsity=sparsity,
            n_input_features=input_dim,
            feature_names=list(feature_names),
            feature_source=feature_source,
        )

    # ---- private ----------------------------------------------------------

    def _prepare_features(
        self,
        team_ids: np.ndarray,
        team_features: pd.DataFrame,
        feature_names: list[str],
        *,
        fit_stats: bool = True,
    ) -> torch.Tensor:
        """Build a standardised feature tensor aligned with *team_ids*.

        Parameters
        ----------
        team_ids:
            Sorted array of all TeamIDs.
        team_features:
            DataFrame with ``TeamID`` and feature columns.
        feature_names:
            Feature columns to extract.
        fit_stats:
            If ``True``, compute and store mean/std.

        Returns
        -------
        torch.Tensor
            Shape ``(n_teams, n_features)``, float32.
        """
        n = len(team_ids)
        n_feat = len(feature_names)

        feat_idx = team_features.set_index("TeamID")
        matrix = np.full((n, n_feat), np.nan, dtype=np.float64)
        for i, tid in enumerate(team_ids):
            if int(tid) in feat_idx.index:
                row = feat_idx.loc[int(tid), feature_names]
                matrix[i] = row.values.astype(np.float64)

        n_missing = int(np.isnan(matrix[:, 0]).sum())
        if n_missing > 0:
            logger.debug(
                "%d / %d teams have no features — will receive zero vector.",
                n_missing,
                n,
            )

        if fit_stats:
            self._feat_mean = np.nanmean(matrix, axis=0)
            self._feat_std = np.nanstd(matrix, axis=0)
            self._feat_std[self._feat_std < 1e-12] = 1.0

        assert self._feat_mean is not None and self._feat_std is not None
        matrix = (matrix - self._feat_mean) / self._feat_std
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

        return torch.tensor(matrix, dtype=torch.float32, device=self._device)

    def _phase1_select_k(
        self,
        train_games: pd.DataFrame,
        val_games: pd.DataFrame,
        team_ids: np.ndarray,
        team_to_idx: dict[int, int],
        conf_tensor: torch.Tensor,
        n_conferences: int,
        builder: PointDifferentialTargetBuilder,
        features_tensor: torch.Tensor,
        input_dim: int,
    ) -> tuple[int, int, float, float, float]:
        """Phase 1: evaluate each candidate *k* and return the champion.

        Returns
        -------
        champion_k, best_epoch, val_loss, train_sign_accuracy, val_sign_accuracy
        """
        num_teams = len(team_ids)
        train_target, train_mask, train_wt = builder.build(
            train_games, team_ids, team_to_idx
        )
        val_target, val_mask, val_wt = builder.build(val_games, team_ids, team_to_idx)

        t_train_target = torch.tensor(
            train_target, dtype=torch.float32, device=self._device
        )
        t_train_mask = torch.tensor(train_mask, device=self._device)
        t_train_wt = torch.tensor(train_wt, dtype=torch.float32, device=self._device)
        t_val_target = torch.tensor(
            val_target, dtype=torch.float32, device=self._device
        )
        t_val_mask = torch.tensor(val_mask, device=self._device)
        t_val_wt = torch.tensor(val_wt, dtype=torch.float32, device=self._device)

        best_k = self._embedding_dims[0]
        best_epoch = 1
        best_val_loss = float("inf")
        champion_state: dict | None = None

        for k in self._embedding_dims:
            model = NeuralCFPointDiffModel(
                input_dim=input_dim,
                n_conferences=n_conferences,
                n_teams=num_teams,
                embedding_dim=k,
                team_conf_indices=conf_tensor,
            ).to(self._device)
            model.set_features(features_tensor)

            epoch, _train_loss, val_loss = self._train_single_model(
                model=model,
                target=t_train_target,
                mask=t_train_mask,
                weights=t_train_wt,
                val_target=t_val_target,
                val_mask=t_val_mask,
                val_weights=t_val_wt,
                max_epochs=self._max_epochs,
                patience=self._patience,
                log_prefix=f"Phase1 k={k}",
            )

            logger.info(
                "  k=%d → best_epoch=%d, train_loss=%.6f, val_loss=%.6f",
                k,
                epoch,
                _train_loss,
                val_loss if val_loss is not None else float("nan"),
            )

            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_k = k
                best_epoch = epoch
                champion_state = {
                    sk: sv.clone() for sk, sv in model.state_dict().items()
                }

        # Reload champion and compute sign accuracy.
        champion_model = NeuralCFPointDiffModel(
            input_dim=input_dim,
            n_conferences=n_conferences,
            n_teams=num_teams,
            embedding_dim=best_k,
            team_conf_indices=conf_tensor,
        ).to(self._device)
        if champion_state is not None:
            champion_model.load_state_dict(champion_state)
        champion_model.set_features(features_tensor)

        champion_model.eval()
        with torch.no_grad():
            pred_matrix = champion_model().cpu().numpy()

        train_acc = self._compute_sign_accuracy(pred_matrix, train_games, team_to_idx)
        val_acc = self._compute_sign_accuracy(pred_matrix, val_games, team_to_idx)

        logger.info(
            "  Champion k=%d — train_sign_acc=%.4f, val_sign_acc=%.4f",
            best_k,
            train_acc,
            val_acc,
        )

        return best_k, best_epoch, best_val_loss, train_acc, val_acc

    def _train_single_model(
        self,
        model: NeuralCFPointDiffModel,
        target: torch.Tensor,
        mask: torch.Tensor,
        weights: torch.Tensor,
        val_target: torch.Tensor | None,
        val_mask: torch.Tensor | None,
        val_weights: torch.Tensor | None,
        max_epochs: int,
        patience: int | None,
        log_prefix: str = "",
    ) -> tuple[int, float, float | None]:
        """Train a single model instance.

        Returns
        -------
        best_epoch, train_loss, val_loss (or None)
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=self._lr)
        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict | None = None
        final_train_loss = float("inf")

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad()

            pred = model()
            huber = self._compute_huber_loss(pred, target, mask, weights)
            sym_pen = self._compute_symmetry_penalty(pred)
            l2_pen = model.l2_penalty()
            loss = huber + self._symmetry_lambda * sym_pen + self._l2_lambda * l2_pen
            loss.backward()
            optimizer.step()

            train_loss_val = loss.item()

            if (
                val_target is not None
                and val_mask is not None
                and val_weights is not None
            ):
                model.eval()
                with torch.no_grad():
                    val_pred = model()
                    v_huber = self._compute_huber_loss(
                        val_pred, val_target, val_mask, val_weights
                    )
                    v_sym = self._compute_symmetry_penalty(val_pred)
                    v_loss = v_huber + self._symmetry_lambda * v_sym
                v_loss_val = v_loss.item()

                if v_loss_val < best_val_loss:
                    best_val_loss = v_loss_val
                    best_epoch = epoch
                    final_train_loss = train_loss_val
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                elif patience is not None and (epoch - best_epoch) >= patience:
                    if log_prefix:
                        logger.debug(
                            "%s: early stop at epoch %d (best=%d).",
                            log_prefix,
                            epoch,
                            best_epoch,
                        )
                    break

                if epoch % _LOG_EVERY == 0 and log_prefix:
                    logger.debug(
                        "%s: epoch %d — train=%.6f, val=%.6f (best=%.6f @%d)",
                        log_prefix,
                        epoch,
                        train_loss_val,
                        v_loss_val,
                        best_val_loss,
                        best_epoch,
                    )
            else:
                best_epoch = epoch
                final_train_loss = train_loss_val
                if epoch % _LOG_EVERY == 0 and log_prefix:
                    logger.debug(
                        "%s: epoch %d — train=%.6f",
                        log_prefix,
                        epoch,
                        train_loss_val,
                    )

        if best_state is not None:
            model.load_state_dict(best_state)

        has_val = val_target is not None
        return best_epoch, final_train_loss, best_val_loss if has_val else None

    # ---- static loss / metric helpers -------------------------------------

    @staticmethod
    def _compute_huber_loss(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        weights: torch.Tensor,
        delta: float = _HUBER_DELTA,
    ) -> torch.Tensor:
        """Weighted Huber loss over observed cells.

        Parameters
        ----------
        predictions, targets:
            Shape ``(n, n)``.
        mask:
            Boolean mask — ``True`` for observed cells.
        weights:
            Per-cell weights (game counts / diagonal weight).
        delta:
            Huber loss transition threshold.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        diff = predictions - targets
        abs_diff = diff.abs()
        huber = torch.where(
            abs_diff <= delta,
            0.5 * diff.pow(2),
            delta * (abs_diff - 0.5 * delta),
        )
        masked_huber = huber[mask]
        masked_w = weights[mask]
        return (masked_huber * masked_w).sum() / masked_w.sum()

    @staticmethod
    def _compute_symmetry_penalty(predictions: torch.Tensor) -> torch.Tensor:
        """Symmetry penalty: pred(i,j) + pred(j,i) should be 0.

        Returns
        -------
        torch.Tensor
            Scalar mean absolute violation.
        """
        return (predictions + predictions.T).abs().mean()

    @staticmethod
    def _compute_sign_accuracy(
        pred_matrix: np.ndarray,
        games: pd.DataFrame,
        team_to_idx: dict[int, int],
    ) -> float:
        """Fraction of games where the sign of the prediction matches the outcome.

        For each game the winner should have ``pred_matrix[w_idx, l_idx] > 0``.
        """
        if games.empty:
            return 0.0
        correct = 0.0
        total = 0
        for row in games.itertuples(index=False):
            w_idx = team_to_idx.get(int(row.WTeamID))
            l_idx = team_to_idx.get(int(row.LTeamID))
            if w_idx is None or l_idx is None:
                continue
            pred_diff = pred_matrix[w_idx, l_idx]
            if pred_diff > 0:
                correct += 1.0
            elif pred_diff == 0:
                correct += 0.5
            total += 1
        return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_neural_cf_point_differential(
    gender: str,
    season: int,
    data: MarchMadnessData,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> NeuralCFPointDiffResult:
    """Train a point-differential NCF model for one (gender, season).

    Parameters
    ----------
    gender:
        ``'M'`` or ``'W'``.
    season:
        Season year.
    data:
        Loaded ``MarchMadnessData`` instance.
    embedding_dims:
        Optional override for candidate embedding dimensions.
    device:
        PyTorch device string.

    Returns
    -------
    NeuralCFPointDiffResult
    """
    d = data.march_madness_data
    if d is None:
        raise RuntimeError("Data not loaded — call load_all_data() first.")

    # 1. Load compact regular-season games.
    if gender == "M":
        reg_all = d.m_reg_compact
        conf_all = d.m_team_conferences
    elif gender == "W":
        reg_all = d.w_reg_compact
        conf_all = d.w_team_conferences
    else:
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    games = reg_all[(reg_all["Season"] == season) & (reg_all["DayNum"] <= 132)].copy()
    if games.empty:
        raise ValueError(
            f"No regular-season games for gender={gender}, season={season}"
        )

    # 2. Team IDs and index mapping.
    team_ids = np.sort(
        np.unique(
            np.concatenate([games["WTeamID"].unique(), games["LTeamID"].unique()])
        )
    )
    team_to_idx: dict[int, int] = {int(tid): i for i, tid in enumerate(team_ids)}

    # 3. Conference index mapping.
    season_conf = conf_all[conf_all["Season"] == season][["TeamID", "ConfAbbrev"]]
    conf_map: dict[int, str] = dict(
        zip(
            season_conf["TeamID"].astype(int),
            season_conf["ConfAbbrev"].astype(str),
        )
    )

    unique_confs = sorted(set(conf_map.values()))
    unknown_label = "UNKNOWN"
    if unknown_label not in unique_confs:
        unique_confs.append(unknown_label)
    conf_to_idx: dict[str, int] = {c: i for i, c in enumerate(unique_confs)}
    n_conferences = len(conf_to_idx)

    n_missing_conf = 0
    conf_indices = np.empty(len(team_ids), dtype=np.int64)
    for i, tid in enumerate(team_ids):
        conf_abbrev = conf_map.get(int(tid))
        if conf_abbrev is None:
            n_missing_conf += 1
            conf_abbrev = unknown_label
        conf_indices[i] = conf_to_idx[conf_abbrev]

    if n_missing_conf > 0:
        logger.warning(
            "%d team(s) have no conference mapping for %s/%d — assigned UNKNOWN.",
            n_missing_conf,
            gender,
            season,
        )

    # 4. Determine feature source and build the callable.
    has_detailed = season >= _DETAILED_MIN_SEASON[gender]

    if has_detailed:
        detailed_all = d.m_reg_detailed if gender == "M" else d.w_reg_detailed
        season_detailed = detailed_all[
            (detailed_all["Season"] == season) & (detailed_all["DayNum"] <= 132)
        ].copy()
        if season_detailed.empty:
            has_detailed = False
            logger.warning(
                "%s/%d: expected detailed data but found none; "
                "falling back to compact features.",
                gender,
                season,
            )

    if has_detailed:
        _feature_builder = FeatureBuilder(min_games=_MIN_GAMES)
        _season_conf_df = conf_all[conf_all["Season"] == season][
            ["TeamID", "ConfAbbrev"]
        ].copy()

        def build_features_fn(
            cutoff: int | None,
        ) -> tuple[pd.DataFrame, list[str], str]:
            feats = _feature_builder.build_team_features(
                detailed_games=season_detailed,
                team_conferences=_season_conf_df,
                gender=gender,
                day_num_cutoff=cutoff,
            )
            if feats.empty:
                return feats, [], "detailed"
            names = [
                c
                for c in feats.columns
                if c not in {"TeamID", "team_conf"}
                and pd.api.types.is_numeric_dtype(feats[c])
            ]
            return feats, names, "detailed"

    else:
        _compact_builder = CompactFeatureBuilder(min_games=_MIN_GAMES)

        def build_features_fn(
            cutoff: int | None,
        ) -> tuple[pd.DataFrame, list[str], str]:
            feats = _compact_builder.build_team_features(
                compact_games=games, day_num_cutoff=cutoff
            )
            if feats.empty:
                return feats, [], "compact"
            names = [
                c
                for c in feats.columns
                if c != "TeamID" and pd.api.types.is_numeric_dtype(feats[c])
            ]
            return feats, names, "compact"

    logger.info(
        "NCF Point Diff — %s/%d: %d teams, %d conferences, %d games, features=%s.",
        gender,
        season,
        len(team_ids),
        n_conferences,
        len(games),
        "detailed" if has_detailed else "compact",
    )

    using_compact_features: bool = not has_detailed
    l2_lambda = _L2_LAMBDA_COMPACT if using_compact_features else _L2_LAMBDA

    # 5. Train.
    engine = _NeuralCFPointDiffTrainingEngine(
        embedding_dims=embedding_dims or list(_EMBEDDING_DIMS),
        device=device,
        l2_lambda=l2_lambda,
    )
    return engine.train(
        games=games,
        team_ids=team_ids,
        team_to_idx=team_to_idx,
        conf_indices=conf_indices,
        n_conferences=n_conferences,
        gender=gender,
        season=season,
        build_features_fn=build_features_fn,
    )


def train_all_neural_cf_point_differential(
    seasons: list[int],
    data: MarchMadnessData,
    genders: list[str] | None = None,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> dict[tuple[str, int], NeuralCFPointDiffResult]:
    """Train point-differential NCF models for multiple (gender, season) pairs.

    Parameters
    ----------
    seasons:
        List of season years.
    data:
        Loaded ``MarchMadnessData`` instance.
    genders:
        Genders to process.  Defaults to ``['M', 'W']``.
    embedding_dims:
        Optional override for embedding dimensions.
    device:
        PyTorch device string.

    Returns
    -------
    dict mapping ``(gender, season)`` → ``NeuralCFPointDiffResult``
    """
    genders = genders or ["M", "W"]
    results: dict[tuple[str, int], NeuralCFPointDiffResult] = {}

    for g in genders:
        for s in seasons:
            try:
                results[(g, s)] = train_neural_cf_point_differential(
                    gender=g,
                    season=s,
                    data=data,
                    embedding_dims=embedding_dims,
                    device=device,
                )
            except ValueError:
                logger.warning("Skipping %s/%d — no data available.", g, s)

    return results


# ---------------------------------------------------------------------------
# __main__ — demo and sanity checks
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    from src.data_loading import MarchMadnessData as _MarchMadnessData

    loader = _MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    SEASON = 2024
    GENDER = "M"

    print(f"\n{'=' * 60}")
    print(f"  Neural CF Point Differential — {GENDER} {SEASON}")
    print(f"{'=' * 60}")

    result = train_neural_cf_point_differential(
        gender=GENDER, season=SEASON, data=loader
    )

    # Summary
    print(f"\n  Champion embedding dim (k): {result.champion_k}")
    print(f"  Training epochs:            {result.best_epoch}")
    print(f"  Train loss:                 {result.train_loss:.6f}")
    print(f"  Val loss:                   {result.val_loss:.6f}")
    print(f"  Train sign accuracy:        {result.train_sign_accuracy:.4f}")
    print(f"  Val sign accuracy:          {result.val_sign_accuracy:.4f}")
    print(f"  Observed cells:             {result.n_observed_cells}")
    print(f"  Matrix sparsity:            {result.matrix_sparsity:.1%}")
    print(f"  Input features:             {result.n_input_features}")
    print(f"  Feature source:             {result.feature_source}")

    pred = result.prediction_matrix
    off_diag = pred[~np.eye(pred.shape[0], dtype=bool)]
    print(f"\n  Prediction matrix shape:    {pred.shape}")
    print(f"  Off-diagonal mean:          {off_diag.mean():.4f}")
    print(f"  Off-diagonal std:           {off_diag.std():.4f}")
    print(f"  Off-diagonal min:           {off_diag.min():.4f}")
    print(f"  Off-diagonal max:           {off_diag.max():.4f}")

    # ---- Sanity checks ----------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  Sanity Checks")
    print(f"{'=' * 60}")

    _counts = [0, 0]  # [passed, failed]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        _counts[0 if condition else 1] += 1

    # 1. Diagonal ~ 0.0
    diag = np.diag(pred)
    diag_dev = np.abs(diag)
    _check(
        "Diagonal values near 0.0",
        bool(abs(diag.mean()) < 0.5),
        f"mean={diag.mean():.4f}, max_dev={diag_dev.max():.4f}",
    )

    # 2. Approximate antisymmetry: pred(i,j) + pred(j,i) ~ 0.0
    sym_err = np.abs(pred + pred.T)
    np.fill_diagonal(sym_err, 0.0)
    _check(
        "Approximate antisymmetry pred(i,j)+pred(j,i)~0",
        bool(sym_err.mean() < 2.0),
        f"mean_error={sym_err.mean():.4f}",
    )

    # 3. All predictions in (-50, 50)
    _check(
        "All predictions in (-50, 50)",
        bool((pred > -_OUTPUT_SCALE).all() and (pred < _OUTPUT_SCALE).all()),
    )

    # 4. No NaN
    _check(
        "No NaN in prediction matrix",
        bool(~np.isnan(pred).any()),
    )

    # 5. predict_matchup antisymmetry
    t_a, t_b = int(result.team_ids[0]), int(result.team_ids[1])
    d_ab = result.predict_matchup(t_a, t_b)
    d_ba = result.predict_matchup(t_b, t_a)
    _check(
        "predict_matchup antisymmetry",
        abs(d_ab + d_ba) < 2.0,
        f"diff(a,b)={d_ab:.4f}  diff(b,a)={d_ba:.4f}",
    )

    # 6. Feature extraction
    features = result.get_prediction_features(t_a, t_b)
    expected_keys = {
        "ncf_pd_predicted_diff",
        "ncf_pd_predicted_diff_reverse",
        "ncf_pd_predicted_diff_avg",
    }
    _check(
        "get_prediction_features returns expected keys",
        set(features.keys()) == expected_keys,
    )

    # 7. Feature metadata
    _check(
        "feature_names populated correctly",
        len(result.feature_names) == result.n_input_features
        and result.n_input_features > 0,
        f"n_features={result.n_input_features}, source={result.feature_source}",
    )

    # 8. Women's model
    print(f"\n  Training W/{SEASON} ...")
    result_w = train_neural_cf_point_differential(
        gender="W", season=SEASON, data=loader
    )
    _check(
        f"Women's model trains successfully (W/{SEASON})",
        result_w.prediction_matrix.shape[0] > 0,
        f"{result_w.prediction_matrix.shape[0]} teams, k={result_w.champion_k}, "
        f"val_loss={result_w.val_loss:.6f}",
    )

    # 9. Additional season
    print("\n  Training M/2022 ...")
    result_2022 = train_neural_cf_point_differential(
        gender="M", season=2022, data=loader
    )
    _check(
        "M/2022 model trains successfully",
        result_2022.prediction_matrix.shape[0] > 0,
        f"{result_2022.prediction_matrix.shape[0]} teams, k={result_2022.champion_k}",
    )

    # 10. Compact feature fallback for old season
    print("\n  Training M/2002 (compact features) ...")
    try:
        result_old = train_neural_cf_point_differential(
            gender="M", season=2002, data=loader
        )
        _check(
            "Old season (M/2002) uses compact features",
            result_old.feature_source == "compact",
            f"{result_old.prediction_matrix.shape[0]} teams, "
            f"n_features={result_old.n_input_features}, "
            f"k={result_old.champion_k}",
        )
    except ValueError as exc:
        _check(
            "Old season (M/2002) handled gracefully",
            True,
            f"ValueError: {exc}",
        )

    print(f"\n{'=' * 60}")
    print(f"  Results: {_counts[0]} passed, {_counts[1]} failed")
    print(f"{'=' * 60}\n")

    sys.exit(0 if _counts[1] == 0 else 1)
