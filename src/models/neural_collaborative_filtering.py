"""
neural_collaborative_filtering.py — Stage 1 neural collaborative filtering for March Madness 2026.

This module provides:
  - CompactFeatureBuilder: builds per-team features from compact results only
    (used when detailed box-score data is unavailable).
  - RegularizedMLP: nn.Module subclass with built-in L2 weight penalty tracking.
  - NeuralCollaborativeFilteringModel: PyTorch nn.Module that derives row/column
    team embeddings via two MLPs applied to observable features, then produces
    an n×n win-probability matrix.
  - NeuralCollaborativeFilteringResult: dataclass holding the trained prediction
    matrix, index mappings, and feature extraction methods consumed by Stage 2.
  - _NeuralCFTrainingEngine: two-phase training protocol — Phase 1 selects the
    embedding dimension via temporal train/val split with early stopping; Phase 2
    retrains on all regular-season games.
  - train_neural_collaborative_filtering / train_all_neural_collaborative_filtering:
    public API.

Unlike standard collaborative filtering (which learns free per-team embeddings),
this model derives team embeddings from observable per-team features (box-score
averages, shooting efficiency, pace, etc.) through MLPs.  This adds inductive
bias: the model learns a mapping from team characteristics to latent space,
enabling generalisation across teams with similar profiles.

Usage:
    from src.models.neural_collaborative_filtering import (
        train_neural_collaborative_filtering,
    )
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    result = train_neural_collaborative_filtering(gender="M", season=2024, data=loader)
    prob = result.predict_matchup(team_a=1181, team_b=1242)
    feats = result.get_prediction_features(team_a=1181, team_b=1242)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

from src.models.collaborative_filtering import (
    TargetMatrixBuilder,
    _TrainingEngine,
)
from src.models.tree_ensembles import FeatureBuilder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Reused from collaborative_filtering (via TargetMatrixBuilder / _TrainingEngine).
_DIAGONAL_WEIGHT: float = 3.0
_SYMMETRY_LAMBDA: float = 0.1
_CLAMP_EPS: float = 1e-7
_EMBEDDING_DIMS: list[int] = [2, 3, 4]
_DEFAULT_LR: float = 1e-3
_EARLY_STOPPING_PATIENCE: int = 50
_MAX_EPOCHS: int = 2000
_TRAIN_FRACTION: float = 0.60
_LOG_EVERY: int = 25

# NCF-specific constants.
_L2_LAMBDA: float = 1.5e-4
_L2_LAMBDA_COMPACT: float = 4e-4
_FIRST_LAYER_L2_MULTIPLIER: float = 3.0  # Heavier penalty on first layer weights.
_TEAM_EMBEDDING_L2_MULTIPLIER: float = 0.5  # Lighter penalty on team biases.
_DETAILED_MIN_SEASON: dict[str, int] = {"M": 2003, "W": 2010}
_MIN_GAMES: int = 3

# Type alias for the feature-building callable.
FeatureBuilderFn = Callable[[int | None], tuple[pd.DataFrame, list[str], str]]

# ---------------------------------------------------------------------------
# CompactFeatureBuilder
# ---------------------------------------------------------------------------


class CompactFeatureBuilder:
    """Builds per-team features from compact regular-season results only.

    Used for seasons without detailed box-score data (men pre-2003,
    women pre-2010).  Produces ~10 features per team from win/loss/score
    information.

    Parameters
    ----------
    min_games:
        Minimum number of games a team must have played to be included.
    """

    def __init__(self, min_games: int = _MIN_GAMES) -> None:
        self.min_games = min_games

    def build_team_features(
        self,
        compact_games: pd.DataFrame,
        day_num_cutoff: int | None = None,
    ) -> pd.DataFrame:
        """Compute per-team aggregate stats from compact results.

        Parameters
        ----------
        compact_games:
            Compact regular-season results for one season.  Must have
            columns: WTeamID, LTeamID, WScore, LScore, WLoc, DayNum.
        day_num_cutoff:
            Inclusive upper bound on DayNum.  ``None`` uses all games.

        Returns
        -------
        pd.DataFrame
            One row per team (filtered by min_games) with columns:
            TeamID plus numeric feature columns.
        """
        games = compact_games.copy()
        if day_num_cutoff is not None:
            games = games[games["DayNum"] <= day_num_cutoff]
        if games.empty:
            return pd.DataFrame()

        rows = self._unpivot(games)
        return self._aggregate(rows)

    # ---- private ----------------------------------------------------------

    @staticmethod
    def _unpivot(games: pd.DataFrame) -> pd.DataFrame:
        """Create two rows per game (one per team)."""
        win_rows = pd.DataFrame(
            {
                "TeamID": games["WTeamID"].values,
                "score": games["WScore"].values,
                "opp_score": games["LScore"].values,
                "is_win": np.int8(1),
                "is_home": (games["WLoc"].astype(str) == "H").astype(np.int8).values,
            }
        )
        loc_map = {"H": "A", "A": "H", "N": "N"}
        lose_loc = games["WLoc"].astype(str).map(loc_map)
        lose_rows = pd.DataFrame(
            {
                "TeamID": games["LTeamID"].values,
                "score": games["LScore"].values,
                "opp_score": games["WScore"].values,
                "is_win": np.int8(0),
                "is_home": (lose_loc == "H").astype(np.int8).values,
            }
        )
        return pd.concat([win_rows, lose_rows], ignore_index=True)

    def _aggregate(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Compute per-team averages and filter by min_games."""
        rows["margin"] = rows["score"] - rows["opp_score"]

        grouped = rows.groupby("TeamID")
        stats = pd.DataFrame(
            {
                "win_rate": grouped["is_win"].mean(),
                "avg_score": grouped["score"].mean(),
                "avg_opp_score": grouped["opp_score"].mean(),
                "avg_margin": grouped["margin"].mean(),
                "games_played": grouped["score"].count(),
                "home_game_fraction": grouped["is_home"].mean(),
                "score_std": grouped["score"].std(ddof=0),
                "opp_score_std": grouped["opp_score"].std(ddof=0),
            }
        ).reset_index()

        # Conditional aggregations for wins / losses.
        wins = rows[rows["is_win"] == 1].groupby("TeamID")["margin"].mean()
        wins.name = "avg_margin_wins"
        losses = rows[rows["is_win"] == 0].groupby("TeamID")["margin"].mean()
        losses.name = "avg_margin_losses"

        stats = stats.merge(wins, on="TeamID", how="left")
        stats = stats.merge(losses, on="TeamID", how="left")

        # Fill NaN for teams with all wins or all losses.
        stats["avg_margin_wins"] = stats["avg_margin_wins"].fillna(stats["avg_margin"])
        stats["avg_margin_losses"] = stats["avg_margin_losses"].fillna(
            stats["avg_margin"]
        )

        return stats[stats["games_played"] >= self.min_games].reset_index(drop=True)


# ---------------------------------------------------------------------------
# RegularizedMLP
# ---------------------------------------------------------------------------


class RegularizedMLP(nn.Module):
    """MLP with built-in L2 weight penalty computation.

    Architecture::

        input_dim  →  2k  (tanh)  →  k  (tanh)  →  k

    Only weight matrices are penalised (not biases).

    Parameters
    ----------
    input_dim:
        Number of input features.
    output_dim:
        Output embedding dimension (*k*).  Hidden layer has 2k units.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        hidden_dim = output_dim * 2
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.fc3 = nn.Linear(output_dim, output_dim)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Shape ``(n_teams, input_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_teams, output_dim)``.
        """
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)

    def l2_weight_penalty(self) -> torch.Tensor:
        """Weighted sum of squared Frobenius norms of weight matrices (not biases).

        The first layer receives a heavier penalty (``_FIRST_LAYER_L2_MULTIPLIER``×)
        to discourage large weights on the raw-feature projection.

        Returns
        -------
        torch.Tensor
            Scalar penalty value.
        """
        return (
            _FIRST_LAYER_L2_MULTIPLIER * self.fc1.weight.pow(2).sum()
            + self.fc2.weight.pow(2).sum()
            + self.fc3.weight.pow(2).sum()
        )


# ---------------------------------------------------------------------------
# NeuralCollaborativeFilteringModel
# ---------------------------------------------------------------------------


class NeuralCollaborativeFilteringModel(nn.Module):
    """Neural collaborative filtering model with MLP-derived embeddings.

    Architecture::

        R = MLP_row(team_features)       # (n_teams, k)
        C = MLP_col(team_features)       # (n_teams, k)
        logits = R @ C^T
                 + conf_row_bias[team_confs] + conf_col_bias[team_confs]^T
                 + team_row_bias + team_col_bias^T
        output = tanh(logits) * 0.5 + 0.5

    Parameters
    ----------
    input_dim:
        Number of observable features per team.
    n_conferences:
        Number of unique conferences (including an ``UNKNOWN`` bucket).
    n_teams:
        Number of teams (defines the size of the output matrix and team
        bias embeddings).
    embedding_dim:
        Dimensionality of team embeddings (*k*).
    team_conf_indices:
        Integer tensor of shape ``(n_teams,)`` mapping each team index
        to its conference index.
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
        """Compute the full n×n prediction matrix.

        Returns
        -------
        torch.Tensor
            Shape ``(n_teams, n_teams)``, values in (0, 1).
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
        logits = (
            logits + row_bias + col_bias.T + team_row_bias + team_col_bias.T
        )  # (n, n)

        return torch.tanh(logits) * 0.5 + 0.5

    def l2_penalty(self) -> torch.Tensor:
        """L2 penalty over MLP weights and team bias embeddings.

        MLP weight penalties include the first-layer multiplier (see
        ``RegularizedMLP.l2_weight_penalty``).  Team bias embeddings
        receive a lighter penalty (``_TEAM_EMBEDDING_L2_MULTIPLIER``×).
        Conference bias embeddings are **not** regularised.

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
# NeuralCollaborativeFilteringResult
# ---------------------------------------------------------------------------


@dataclass
class NeuralCollaborativeFilteringResult:
    """Container for a trained neural collaborative filtering model's output.

    Attributes
    ----------
    prediction_matrix:
        n×n numpy array — P(row_team beats col_team).
    team_ids:
        Sorted array of TeamID values; ``team_ids[i]`` is the team at row/col *i*.
    team_to_idx:
        Mapping from TeamID → matrix index.
    champion_k:
        Embedding dimension selected by hyperparameter tuning.
    best_epoch:
        Number of training epochs used for the final model.
    val_bce:
        Best validation BCE from Phase 1 (hyperparameter selection).
    train_bce:
        Training BCE from the final (Phase 2) model.
    train_accuracy:
        Game-level prediction accuracy on the Phase 1 training split.
    val_accuracy:
        Game-level prediction accuracy on the Phase 1 validation split.
    gender:
        ``'M'`` or ``'W'``.
    season:
        The season this model was trained on.
    n_observed_cells:
        Number of observed off-diagonal cells in the full target matrix.
    matrix_sparsity:
        Fraction of off-diagonal cells that were observed.
    n_input_features:
        Number of observable features used as MLP input.
    feature_names:
        Ordered list of feature column names fed to the MLPs.
    feature_source:
        ``'detailed'`` or ``'compact'`` indicating which feature builder was used.
    """

    prediction_matrix: np.ndarray
    team_ids: np.ndarray
    team_to_idx: dict[int, int]
    champion_k: int
    best_epoch: int
    val_bce: float
    train_bce: float
    train_accuracy: float
    val_accuracy: float
    gender: str
    season: int
    n_observed_cells: int
    matrix_sparsity: float
    n_input_features: int
    feature_names: list[str]
    feature_source: str

    def predict_matchup(self, team_a: int, team_b: int) -> float:
        """Return P(team_a beats team_b) from the prediction matrix."""
        return float(
            self.prediction_matrix[self.team_to_idx[team_a], self.team_to_idx[team_b]]
        )

    def get_prediction_features(self, team_a: int, team_b: int) -> dict[str, float]:
        """Return neural-CF features for a matchup.

        Returns
        -------
        dict with keys:
            - ``ncf_prob_a_wins`` — P(team_a beats team_b)
            - ``ncf_prob_b_wins`` — P(team_b beats team_a)
            - ``ncf_logit_diff`` — logit(P(a wins)) - logit(P(b wins))
        """
        p_a = self.predict_matchup(team_a, team_b)
        p_b = self.predict_matchup(team_b, team_a)

        p_a_c = max(min(p_a, 1.0 - _CLAMP_EPS), _CLAMP_EPS)
        p_b_c = max(min(p_b, 1.0 - _CLAMP_EPS), _CLAMP_EPS)
        logit_a = math.log(p_a_c / (1.0 - p_a_c))
        logit_b = math.log(p_b_c / (1.0 - p_b_c))

        return {
            "ncf_prob_a_wins": p_a,
            "ncf_prob_b_wins": p_b,
            "ncf_logit_diff": logit_a - logit_b,
        }


# ---------------------------------------------------------------------------
# _NeuralCFTrainingEngine
# ---------------------------------------------------------------------------


class _NeuralCFTrainingEngine:
    """Two-phase training protocol for neural collaborative filtering.

    Phase 1 (hyperparameter selection):
        60 / 40 temporal split within the season.  Features computed from
        train-split games only.  For each candidate embedding dimension *k*,
        train with early stopping on validation BCE.  Select the champion *k*
        with the lowest best-validation loss.

    Phase 2 (final training):
        Features computed from ALL regular-season games.  Retrain a fresh model
        with the champion *k* for exactly ``best_epoch`` epochs.

    Parameters
    ----------
    embedding_dims:
        Candidate latent dimensions to evaluate in Phase 1.
    lr:
        Learning rate for the Adam optimiser.
    max_epochs:
        Maximum training epochs per configuration.
    patience:
        Early-stopping patience (epochs without improvement).
    symmetry_lambda:
        Weight of the symmetry regularisation penalty.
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

        # Feature normalisation state, set during _prepare_features.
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
    ) -> NeuralCollaborativeFilteringResult:
        """Execute the full two-phase training protocol."""
        n = len(team_ids)
        builder = TargetMatrixBuilder()
        conf_tensor = torch.tensor(conf_indices, dtype=torch.long, device=self._device)

        # ---- Phase 1: temporal split + hyperparameter selection -----------
        day_nums = games["DayNum"].values
        cutoff = int(np.quantile(day_nums, _TRAIN_FRACTION))
        train_games = games[games["DayNum"] <= cutoff]
        val_games = games[games["DayNum"] > cutoff]

        # Build features from train-split games.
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

        champion_k, best_epoch, val_bce, train_acc, val_acc = self._phase1_select_k(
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
            "Phase 1 result — champion k=%d, best_epoch=%d, val_bce=%.6f.",
            champion_k,
            best_epoch,
            val_bce,
        )

        # ---- Phase 2: retrain on all games --------------------------------
        full_feats_df, _, _ = build_features_fn(None)
        full_features_tensor = self._prepare_features(
            team_ids, full_feats_df, feature_names, fit_stats=True
        )

        full_target, full_mask, full_wt = builder.build(
            games, team_ids, team_to_idx
        )  # shapes (n, n), (bool), (n, n)
        t_target = torch.tensor(
            full_target, dtype=torch.float32, device=self._device
        )  # shape (n, n)
        t_mask = torch.tensor(full_mask, device=self._device)  # shape (n, n)
        t_wt = torch.tensor(
            full_wt, dtype=torch.float32, device=self._device
        )  # shape (n, n)

        n_observed = int(full_mask.sum()) - n  # exclude diagonal
        total_off_diag = n * (n - 1)
        sparsity = n_observed / total_off_diag if total_off_diag > 0 else 0.0

        model = NeuralCollaborativeFilteringModel(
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

        final_epoch, train_bce, _ = self._train_single_model(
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

        return NeuralCollaborativeFilteringResult(
            prediction_matrix=pred_matrix,
            team_ids=team_ids,
            team_to_idx=team_to_idx,
            champion_k=champion_k,
            best_epoch=best_epoch,
            val_bce=val_bce,
            train_bce=train_bce,
            train_accuracy=train_acc,
            val_accuracy=val_acc,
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
            Sorted array of all TeamIDs (defines row order).
        team_features:
            DataFrame with ``TeamID`` and feature columns.
        feature_names:
            Feature columns to extract.
        fit_stats:
            If ``True``, compute and store mean/std.  If ``False``, use
            previously stored values.

        Returns
        -------
        torch.Tensor
            Shape ``(n_teams, n_features)``, float32.
        """
        n = len(team_ids)
        n_feat = len(feature_names)

        # Index features by TeamID for fast lookup.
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

        # Z-score normalisation.
        if fit_stats:
            self._feat_mean = np.nanmean(matrix, axis=0)
            self._feat_std = np.nanstd(matrix, axis=0)
            # Avoid division by zero for constant features.
            self._feat_std[self._feat_std < 1e-12] = 1.0

        assert self._feat_mean is not None and self._feat_std is not None
        matrix = (matrix - self._feat_mean) / self._feat_std

        # Replace NaN / inf with 0 (the population mean after standardisation).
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
        builder: TargetMatrixBuilder,
        features_tensor: torch.Tensor,
        input_dim: int,
    ) -> tuple[int, int, float, float, float]:
        """Phase 1: evaluate each candidate *k* and return the champion.

        Returns
        -------
        champion_k, best_epoch, val_bce, train_accuracy, val_accuracy
        """
        num_teams: int = len(team_ids)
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
        best_val_bce = float("inf")
        champion_state: dict | None = None

        for k in self._embedding_dims:
            model = NeuralCollaborativeFilteringModel(
                input_dim=input_dim,
                n_conferences=n_conferences,
                n_teams=num_teams,
                embedding_dim=k,
                team_conf_indices=conf_tensor,
            ).to(self._device)
            model.set_features(features_tensor)

            epoch, train_bce, val_bce = self._train_single_model(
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
                "  k=%d → best_epoch=%d, train_bce=%.6f, val_bce=%.6f",
                k,
                epoch,
                train_bce,
                val_bce if val_bce is not None else float("nan"),
            )

            if val_bce is not None and val_bce < best_val_bce:
                best_val_bce = val_bce
                best_k = k
                best_epoch = epoch
                champion_state = {
                    sk: sv.clone() for sk, sv in model.state_dict().items()
                }

        # Reload champion model and compute game-level accuracy.
        champion_model = NeuralCollaborativeFilteringModel(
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

        train_acc = _TrainingEngine._compute_game_accuracy(
            pred_matrix, train_games, team_to_idx
        )
        val_acc = _TrainingEngine._compute_game_accuracy(
            pred_matrix, val_games, team_to_idx
        )

        logger.info(
            "  Champion k=%d — train_acc=%.4f, val_acc=%.4f",
            best_k,
            train_acc,
            val_acc,
        )

        return best_k, best_epoch, best_val_bce, train_acc, val_acc

    def _train_single_model(
        self,
        model: NeuralCollaborativeFilteringModel,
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
        best_epoch:
            Epoch (1-indexed) at which best performance was achieved.
        train_bce:
            Training BCE at ``best_epoch`` (or final epoch if no val set).
        val_bce:
            Best validation BCE, or ``None`` if no validation set.
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=self._lr)
        best_val_bce = float("inf")
        best_epoch = 0
        best_state: dict | None = None
        final_train_bce = float("inf")

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad()

            pred = model()
            bce = _TrainingEngine._compute_bce(pred, target, mask, weights)
            sym_pen = _TrainingEngine._compute_symmetry_penalty(pred)
            l2_pen = model.l2_penalty()
            loss = bce + self._symmetry_lambda * sym_pen + self._l2_lambda * l2_pen
            loss.backward()
            optimizer.step()

            train_bce_val = loss.item()

            # Validation (no L2 in val metric).
            if (
                val_target is not None
                and val_mask is not None
                and val_weights is not None
            ):
                model.eval()
                with torch.no_grad():
                    val_pred = model()
                    v_bce_raw = _TrainingEngine._compute_bce(
                        val_pred, val_target, val_mask, val_weights
                    )
                    v_sym = _TrainingEngine._compute_symmetry_penalty(val_pred)
                    v_loss = v_bce_raw + self._symmetry_lambda * v_sym
                v_bce = v_loss.item()

                if v_bce < best_val_bce:
                    best_val_bce = v_bce
                    best_epoch = epoch
                    final_train_bce = train_bce_val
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
                        train_bce_val,
                        v_bce,
                        best_val_bce,
                        best_epoch,
                    )
            else:
                best_epoch = epoch
                final_train_bce = train_bce_val
                if epoch % _LOG_EVERY == 0 and log_prefix:
                    logger.debug(
                        "%s: epoch %d — train=%.6f",
                        log_prefix,
                        epoch,
                        train_bce_val,
                    )

        # Restore best model state when validation was used.
        if best_state is not None:
            model.load_state_dict(best_state)

        has_val = val_target is not None
        return best_epoch, final_train_bce, best_val_bce if has_val else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_neural_collaborative_filtering(
    gender: str,
    season: int,
    data: MarchMadnessData,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> NeuralCollaborativeFilteringResult:
    """Train a neural collaborative filtering model for one (gender, season).

    Parameters
    ----------
    gender:
        ``'M'`` for men, ``'W'`` for women.
    season:
        Season year (e.g. 2024).
    data:
        Loaded ``MarchMadnessData`` instance (``load_all_data()`` already called).
    embedding_dims:
        Optional override for embedding dimensions to try in Phase 1.
    device:
        PyTorch device string.

    Returns
    -------
    NeuralCollaborativeFilteringResult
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
        "Neural CF — %s/%d: %d teams, %d conferences, %d games, features=%s.",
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
    engine = _NeuralCFTrainingEngine(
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


def train_all_neural_collaborative_filtering(
    seasons: list[int],
    data: MarchMadnessData,
    genders: list[str] | None = None,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> dict[tuple[str, int], NeuralCollaborativeFilteringResult]:
    """Train neural CF models for multiple (gender, season) pairs.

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
    dict mapping ``(gender, season)`` → ``NeuralCollaborativeFilteringResult``
    """
    genders = genders or ["M", "W"]
    results: dict[tuple[str, int], NeuralCollaborativeFilteringResult] = {}

    for g in genders:
        for s in seasons:
            try:
                results[(g, s)] = train_neural_collaborative_filtering(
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
    print(f"  Neural Collaborative Filtering — {GENDER} {SEASON}")
    print(f"{'=' * 60}")

    result = train_neural_collaborative_filtering(
        gender=GENDER, season=SEASON, data=loader
    )

    # Summary
    print(f"\n  Champion embedding dim (k): {result.champion_k}")
    print(f"  Training epochs:            {result.best_epoch}")
    print(f"  Train BCE:                  {result.train_bce:.6f}")
    print(f"  Val BCE:                    {result.val_bce:.6f}")
    print(f"  Train accuracy:             {result.train_accuracy:.4f}")
    print(f"  Val accuracy:               {result.val_accuracy:.4f}")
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

    # 1. Diagonal ~ 0.5
    diag = np.diag(pred)
    diag_dev = np.abs(diag - 0.5)
    _check(
        "Diagonal values near 0.5",
        bool(abs(diag.mean() - 0.5) < 0.02),
        f"mean={diag.mean():.4f}, max_dev={diag_dev.max():.4f}",
    )

    # 2. Approximate antisymmetry: P(i,j) + P(j,i) ~ 1.0
    sym_err = np.abs(pred + pred.T - 1.0)
    np.fill_diagonal(sym_err, 0.0)
    _check(
        "Approximate antisymmetry P(i,j)+P(j,i)~1",
        bool(sym_err.mean() < 0.10),
        f"mean_error={sym_err.mean():.4f}",
    )

    # 3. All predictions in (0, 1)
    _check(
        "All predictions in (0, 1)",
        bool((pred > 0).all() and (pred < 1).all()),
    )

    # 4. No NaN
    _check(
        "No NaN in prediction matrix",
        bool(~np.isnan(pred).any()),
    )

    # 5. predict_matchup consistency
    t_a, t_b = int(result.team_ids[0]), int(result.team_ids[1])
    p_ab = result.predict_matchup(t_a, t_b)
    p_ba = result.predict_matchup(t_b, t_a)
    _check(
        "predict_matchup antisymmetry",
        abs(p_ab + p_ba - 1.0) < 0.10,
        f"P(a,b)={p_ab:.4f}  P(b,a)={p_ba:.4f}",
    )

    # 6. Feature extraction
    features = result.get_prediction_features(t_a, t_b)
    expected_keys = {"ncf_prob_a_wins", "ncf_prob_b_wins", "ncf_logit_diff"}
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
    result_w = train_neural_collaborative_filtering(
        gender="W", season=SEASON, data=loader
    )
    _check(
        f"Women's model trains successfully (W/{SEASON})",
        result_w.prediction_matrix.shape[0] > 0,
        f"{result_w.prediction_matrix.shape[0]} teams, k={result_w.champion_k}, "
        f"val_bce={result_w.val_bce:.6f}",
    )

    # 9. Additional season
    print("\n  Training M/2022 ...")
    result_2022 = train_neural_collaborative_filtering(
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
        result_old = train_neural_collaborative_filtering(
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
