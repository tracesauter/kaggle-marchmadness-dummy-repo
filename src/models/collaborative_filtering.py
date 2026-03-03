"""
collaborative_filtering.py — Stage 1 collaborative filtering for March Madness 2026.

This module provides:
  - TargetMatrixBuilder: converts regular-season game results into an n×n target
    matrix of probability-like values, where cell (i, j) reflects how convincingly
    team i beat team j across their regular-season matchups.
  - CollaborativeFilteringModel: PyTorch nn.Module that learns row and column team
    embeddings plus conference biases to factorise the target matrix into predicted
    win probabilities.
  - CollaborativeFilteringResult: dataclass holding the trained prediction matrix,
    index mappings, and feature extraction methods consumed by the Stage 2 model.
  - _TrainingEngine: two-phase training protocol — Phase 1 selects the embedding
    dimension via temporal train/val split with early stopping; Phase 2 retrains on
    all regular-season games.
  - train_collaborative_filtering / train_all_collaborative_filtering: public API.

Only compact results (scores + location) are required, so the model can be trained
for all seasons back to 1985 (men) / 1998 (women).

Usage:
    from src.models.collaborative_filtering import train_collaborative_filtering
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()

    result = train_collaborative_filtering(gender="M", season=2024, data=loader)
    prob = result.predict_matchup(team_a=1181, team_b=1242)
    feats = result.get_prediction_features(team_a=1181, team_b=1242)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# (threshold, probability_value) — threshold is the *minimum* margin for that bucket.
# Applied from the winning (positive-margin) side; losing side is 1 - value.
_MARGIN_BINS: list[tuple[int, float]] = [
    (31, 1.00),  # won by > 30
    (21, 0.97),  # won by 21–30
    (11, 0.94),  # won by 11–20
    (1, 0.80),  # won by 1–10
]
_TIE_VALUE: float = 0.50

_HOME_COURT_ADJUSTMENT: float = 0.005
_DIAGONAL_WEIGHT: float = 3.0

_SYMMETRY_LAMBDA: float = 0.1

_EMBEDDING_DIMS: list[int] = [4, 5, 6, 7]
_DEFAULT_LR: float = 1e-3
_EARLY_STOPPING_PATIENCE: int = 50
_MAX_EPOCHS: int = 2000
_TRAIN_FRACTION: float = 0.60
_LOG_EVERY: int = 25
_CLAMP_EPS: float = 1e-7

# ---------------------------------------------------------------------------
# TargetMatrixBuilder
# ---------------------------------------------------------------------------


class TargetMatrixBuilder:
    """Constructs the n×n target matrix from regular-season game results.

    Each cell (i, j) represents a probability-like score for team *i* beating
    team *j*, mapped from point differential through a nonlinear bucketing
    scheme with a home-court adjustment applied per game before averaging.

    Parameters
    ----------
    home_adjustment:
        Probability nudge applied per game: subtracted from the home team's
        raw probability value, added to the away team's.  Neutral games get
        no adjustment.
    """

    def __init__(self, home_adjustment: float = _HOME_COURT_ADJUSTMENT) -> None:
        self._home_adjustment = home_adjustment

    # ---- public -----------------------------------------------------------

    def build(
        self,
        games: pd.DataFrame,
        team_ids: np.ndarray,
        team_to_idx: dict[int, int],
        diagonal_weight: float = _DIAGONAL_WEIGHT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build target matrix, observation mask, and weight matrix.

        Parameters
        ----------
        games:
            Regular-season compact results for one (gender, season).  Must
            contain columns: WTeamID, LTeamID, WScore, LScore, WLoc.
        team_ids:
            Sorted array of all TeamID values for this season.
        team_to_idx:
            Mapping from TeamID → row/column index in the matrix.
        diagonal_weight:
            Weight assigned to diagonal cells (team-vs-self = 0.5).

        Returns
        -------
        target_matrix:
            Shape (n, n), float32.  Cell (i, j) = average mapped probability
            across all games between team *i* and team *j*, from team *i*'s
            perspective.  Diagonal = 0.5.
        observed_mask:
            Shape (n, n), bool.  True for cells with at least one observed
            game (including the diagonal).
        weight_matrix:
            Shape (n, n), float32.  Each observed cell is weighted by the
            number of games between that pair; diagonal cells are weighted
            by ``diagonal_weight``; unobserved cells are 0.
        """
        n = len(team_ids)
        accum = np.zeros((n, n), dtype=np.float64)
        count = np.zeros((n, n), dtype=np.int32)

        for row in games.itertuples(index=False):
            w_id: int = int(row.WTeamID)
            l_id: int = int(row.LTeamID)
            w_idx = team_to_idx[w_id]
            l_idx = team_to_idx[l_id]
            margin = int(row.WScore) - int(row.LScore)
            w_loc: str = str(row.WLoc)

            # Winner's raw probability
            raw_w = self._margin_to_probability(margin)

            # Home-court adjustment from the winner's perspective
            adj_w = self._apply_home_adjustment(raw_w, w_loc, is_winner=True)
            adj_l = self._apply_home_adjustment(1.0 - raw_w, w_loc, is_winner=False)

            # (winner row, loser col) and (loser row, winner col)
            accum[w_idx, l_idx] += adj_w
            accum[l_idx, w_idx] += adj_l
            count[w_idx, l_idx] += 1
            count[l_idx, w_idx] += 1

        # Average where observed
        observed = count > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(observed, accum / count, 0.0).astype(np.float32)

        # Clamp observed values to [0.001, 0.999] — home adjustment can push
        # extreme margins slightly outside [0, 1].
        np.clip(target, 0.001, 0.999, out=target)

        # Weight matrix: game count per cell, diagonal gets fixed weight
        weight = count.astype(np.float32)
        np.fill_diagonal(weight, diagonal_weight)

        # Diagonal = 0.5
        np.fill_diagonal(target, 0.5)
        np.fill_diagonal(observed, True)

        return target, observed, weight

    # ---- private ----------------------------------------------------------

    @staticmethod
    def _margin_to_probability(margin: int) -> float:
        """Map a positive point differential to a probability in [0, 1].

        ``margin`` must be >= 0 (the winning team's margin).  The caller is
        responsible for passing a non-negative value.
        """
        if margin == 0:
            return _TIE_VALUE
        for threshold, value in _MARGIN_BINS:
            if margin >= threshold:
                return value
        return _TIE_VALUE  # pragma: no cover — defensive fallback

    def _apply_home_adjustment(
        self, raw_prob: float, w_loc: str, *, is_winner: bool
    ) -> float:
        """Apply home-court adjustment to a single game's probability value.

        Parameters
        ----------
        raw_prob:
            The unadjusted probability from the focal team's perspective.
        w_loc:
            'H', 'A', or 'N' from the **winning** team's perspective.
        is_winner:
            True if the focal team is the winning team.
        """
        if w_loc == "N":
            return raw_prob

        # Determine whether the focal team was home or away.
        if w_loc == "H":
            focal_is_home = is_winner
        else:  # w_loc == "A"
            focal_is_home = not is_winner

        if focal_is_home:
            return raw_prob - self._home_adjustment
        return raw_prob + self._home_adjustment


# ---------------------------------------------------------------------------
# CollaborativeFilteringModel
# ---------------------------------------------------------------------------


class CollaborativeFilteringModel(nn.Module):
    """Matrix-factorisation model for team-vs-team win probability estimation.

    Architecture
    ------------
    - Row embeddings R : (n_teams, k)
    - Column embeddings C : (n_teams, k)
    - Conference row bias : (n_conferences, 1)
    - Conference column bias : (n_conferences, 1)

    Forward::

        logits = R @ C^T + conf_row_bias[team_confs] + conf_col_bias[team_confs]^T
        output = tanh(logits) * 0.5 + 0.5

    Parameters
    ----------
    n_teams:
        Number of teams in the season.
    n_conferences:
        Number of unique conferences (including an "UNKNOWN" bucket).
    embedding_dim:
        Dimensionality of team embeddings (*k*).
    team_conf_indices:
        Integer tensor of shape (n_teams,) mapping each team index to its
        conference index.
    """

    def __init__(
        self,
        n_teams: int,
        n_conferences: int,
        embedding_dim: int,
        team_conf_indices: torch.Tensor,
    ) -> None:
        super().__init__()
        self.row_embeddings = nn.Embedding(n_teams, embedding_dim)
        self.col_embeddings = nn.Embedding(n_teams, embedding_dim)
        self.conf_row_bias = nn.Embedding(n_conferences, 1)
        self.conf_col_bias = nn.Embedding(n_conferences, 1)

        self.register_buffer("team_conf_indices", team_conf_indices)

        # Initialisation
        nn.init.xavier_uniform_(self.row_embeddings.weight)
        nn.init.xavier_uniform_(self.col_embeddings.weight)
        nn.init.zeros_(self.conf_row_bias.weight)
        nn.init.zeros_(self.conf_col_bias.weight)

    def forward(self) -> torch.Tensor:
        """Compute the full n×n prediction matrix.

        Returns
        -------
        torch.Tensor
            Shape (n_teams, n_teams), values in (0, 1).
        """
        R = self.row_embeddings.weight  # (n, k)
        C = self.col_embeddings.weight  # (n, k)
        logits = R @ C.T  # (n, n)

        row_bias = self.conf_row_bias(self.team_conf_indices)  # (n, 1)
        col_bias = self.conf_col_bias(self.team_conf_indices)  # (n, 1)
        logits = logits + row_bias + col_bias.T  # (n, n)

        return torch.tanh(logits) * 0.5 + 0.5


# ---------------------------------------------------------------------------
# CollaborativeFilteringResult
# ---------------------------------------------------------------------------


@dataclass
class CollaborativeFilteringResult:
    """Container for a trained collaborative filtering model's output.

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
        Game-level prediction accuracy on the Phase 1 training split
        (fraction of games where the predicted winner matches actual winner).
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

    def predict_matchup(self, team_a: int, team_b: int) -> float:
        """Return P(team_a beats team_b) from the prediction matrix."""
        return float(
            self.prediction_matrix[self.team_to_idx[team_a], self.team_to_idx[team_b]]
        )

    def get_prediction_features(self, team_a: int, team_b: int) -> dict[str, float]:
        """Return collaborative-filtering features for a matchup.

        Returns
        -------
        dict with keys:
            - ``cf_prob_a_wins`` — P(team_a beats team_b)
            - ``cf_prob_b_wins`` — P(team_b beats team_a)
            - ``cf_logit_diff`` — logit(P(a wins)) - logit(P(b wins))
        """
        p_a = self.predict_matchup(team_a, team_b)
        p_b = self.predict_matchup(team_b, team_a)

        # Clamp before logit to avoid log(0)
        p_a_c = max(min(p_a, 1.0 - _CLAMP_EPS), _CLAMP_EPS)
        p_b_c = max(min(p_b, 1.0 - _CLAMP_EPS), _CLAMP_EPS)
        logit_a = math.log(p_a_c / (1.0 - p_a_c))
        logit_b = math.log(p_b_c / (1.0 - p_b_c))

        return {
            "cf_prob_a_wins": p_a,
            "cf_prob_b_wins": p_b,
            "cf_logit_diff": logit_a - logit_b,
        }


# ---------------------------------------------------------------------------
# _TrainingEngine
# ---------------------------------------------------------------------------


class _TrainingEngine:
    """Two-phase training protocol for collaborative filtering.

    Phase 1 (hyperparameter selection):
        60 / 40 temporal split within the season.  For each candidate embedding
        dimension *k*, train with early stopping on validation BCE.  Select the
        champion *k* with the lowest best-validation loss.

    Phase 2 (final training):
        Retrain a fresh model with the champion *k* on ALL regular-season games
        for exactly ``best_epoch`` epochs (no early stopping).

    Parameters
    ----------
    embedding_dims:
        Candidate latent dimensions to evaluate in Phase 1.
    lr:
        Learning rate for the Adam optimiser.
    max_epochs:
        Maximum training epochs per configuration.
    patience:
        Early-stopping patience (number of epochs without improvement).
    symmetry_lambda:
        Weight of the symmetry regularisation penalty.  The penalty is the
        mean of ``|pred(i,j) + pred(j,i) - 1|`` over the full n×n matrix,
        encouraging P(i beats j) + P(j beats i) ≈ 1.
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
        device: str = "cpu",
    ) -> None:
        self._embedding_dims = embedding_dims or list(_EMBEDDING_DIMS)
        self._lr = lr
        self._max_epochs = max_epochs
        self._patience = patience
        self._symmetry_lambda = symmetry_lambda
        self._device = torch.device(device)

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
    ) -> CollaborativeFilteringResult:
        """Execute the full two-phase training protocol."""
        n = len(team_ids)
        builder = TargetMatrixBuilder()
        conf_tensor = torch.tensor(conf_indices, dtype=torch.long, device=self._device)

        # ---- Phase 1: temporal split + hyperparameter selection -----------
        day_nums = games["DayNum"].values
        cutoff = int(np.quantile(day_nums, _TRAIN_FRACTION))
        train_games = games[games["DayNum"] <= cutoff]
        val_games = games[games["DayNum"] > cutoff]

        logger.info(
            "Phase 1 — %s/%d: %d train games (DayNum<=%d), %d val games, %d teams.",
            gender,
            season,
            len(train_games),
            cutoff,
            len(val_games),
            n,
        )

        champion_k, best_epoch, val_bce, train_acc, val_acc = self._phase1_select_k(
            train_games=train_games,
            val_games=val_games,
            team_ids=team_ids,
            team_to_idx=team_to_idx,
            conf_tensor=conf_tensor,
            n_conferences=n_conferences,
            n=n,
            builder=builder,
        )

        logger.info(
            "Phase 1 result — champion k=%d, best_epoch=%d, val_bce=%.6f.",
            champion_k,
            best_epoch,
            val_bce,
        )

        # ---- Phase 2: retrain on all games --------------------------------
        full_target, full_mask, full_wt = builder.build(games, team_ids, team_to_idx)
        t_target = torch.tensor(full_target, dtype=torch.float32, device=self._device)
        t_mask = torch.tensor(full_mask, device=self._device)
        t_wt = torch.tensor(full_wt, dtype=torch.float32, device=self._device)

        n_observed = int(full_mask.sum()) - n  # exclude diagonal
        total_off_diag = n * (n - 1)
        sparsity = n_observed / total_off_diag if total_off_diag > 0 else 0.0

        model = CollaborativeFilteringModel(
            n_teams=n,
            n_conferences=n_conferences,
            embedding_dim=champion_k,
            team_conf_indices=conf_tensor,
        ).to(self._device)

        logger.info(
            "Phase 2 — retraining with k=%d for %d epochs on %d observed cells.",
            champion_k,
            best_epoch,
            n_observed + n,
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

        return CollaborativeFilteringResult(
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
        )

    # ---- private ----------------------------------------------------------

    def _phase1_select_k(
        self,
        train_games: pd.DataFrame,
        val_games: pd.DataFrame,
        team_ids: np.ndarray,
        team_to_idx: dict[int, int],
        conf_tensor: torch.Tensor,
        n_conferences: int,
        n: int,
        builder: TargetMatrixBuilder,
    ) -> tuple[int, int, float, float, float]:
        """Phase 1: evaluate each candidate *k* and return the champion.

        Returns
        -------
        champion_k, best_epoch, val_bce, train_accuracy, val_accuracy
        """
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
            model = CollaborativeFilteringModel(
                n_teams=n,
                n_conferences=n_conferences,
                embedding_dim=k,
                team_conf_indices=conf_tensor,
            ).to(self._device)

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

        # Reload champion model and compute game-level accuracy
        champion_model = CollaborativeFilteringModel(
            n_teams=n,
            n_conferences=n_conferences,
            embedding_dim=best_k,
            team_conf_indices=conf_tensor,
        ).to(self._device)
        if champion_state is not None:
            champion_model.load_state_dict(champion_state)

        champion_model.eval()
        with torch.no_grad():
            pred_matrix = champion_model().cpu().numpy()

        train_acc = self._compute_game_accuracy(pred_matrix, train_games, team_to_idx)
        val_acc = self._compute_game_accuracy(pred_matrix, val_games, team_to_idx)

        logger.info(
            "  Champion k=%d — train_acc=%.4f, val_acc=%.4f",
            best_k,
            train_acc,
            val_acc,
        )

        return best_k, best_epoch, best_val_bce, train_acc, val_acc

    def _train_single_model(
        self,
        model: CollaborativeFilteringModel,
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
            bce = self._compute_bce(pred, target, mask, weights)
            sym_pen = self._compute_symmetry_penalty(pred)
            loss = bce + self._symmetry_lambda * sym_pen
            loss.backward()
            optimizer.step()

            train_bce_val = loss.item()

            # Validation
            if (
                val_target is not None
                and val_mask is not None
                and val_weights is not None
            ):
                model.eval()
                with torch.no_grad():
                    val_pred = model()
                    v_bce_raw = self._compute_bce(
                        val_pred, val_target, val_mask, val_weights
                    )
                    v_sym = self._compute_symmetry_penalty(val_pred)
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
                        "%s: epoch %d — train_bce=%.6f, val_bce=%.6f (best=%.6f @%d)",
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
                        "%s: epoch %d — train_bce=%.6f",
                        log_prefix,
                        epoch,
                        train_bce_val,
                    )

        # Restore best model state when validation was used
        if best_state is not None:
            model.load_state_dict(best_state)

        has_val = val_target is not None
        return best_epoch, final_train_bce, best_val_bce if has_val else None

    @staticmethod
    def _compute_bce(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted binary cross-entropy over masked cells.

        Each observed cell contributes proportionally to its weight (game
        count for off-diagonal cells, ``_DIAGONAL_WEIGHT`` for the diagonal).
        """
        pred_clamped = predictions.clamp(_CLAMP_EPS, 1.0 - _CLAMP_EPS)
        bce_all = -(
            targets * pred_clamped.log() + (1.0 - targets) * (1.0 - pred_clamped).log()
        )
        masked_bce = bce_all[mask]
        masked_w = weights[mask]
        return (masked_bce * masked_w).sum() / masked_w.sum()

    @staticmethod
    def _compute_symmetry_penalty(predictions: torch.Tensor) -> torch.Tensor:
        """Mean absolute symmetry violation over the full n×n matrix.

        Computes ``mean(|P(i,j) + P(j,i) - 1|)`` across all (i, j) pairs.
        This encourages P(i beats j) + P(j beats i) ≈ 1 and, as a side
        effect, pulls diagonal entries toward 0.5.
        """
        return (predictions + predictions.T - 1.0).abs().mean()

    @staticmethod
    def _compute_game_accuracy(
        pred_matrix: np.ndarray,
        games: pd.DataFrame,
        team_to_idx: dict[int, int],
    ) -> float:
        """Compute game-level prediction accuracy from an n×n prediction matrix.

        For each game, the model's predicted probability that the winning team
        beats the losing team is looked up from the matrix.  If P > 0.5 the
        prediction is correct; if P < 0.5 it is incorrect; P == 0.5 counts as
        half correct.

        Returns
        -------
        Accuracy in [0, 1].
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
            p_w = pred_matrix[w_idx, l_idx]  # P(winner beats loser)
            if p_w > 0.5:
                correct += 1.0
            elif p_w == 0.5:
                correct += 0.5
            total += 1
        return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_collaborative_filtering(
    gender: str,
    season: int,
    data: MarchMadnessData,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> CollaborativeFilteringResult:
    """Train a collaborative filtering model for one (gender, season).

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
    CollaborativeFilteringResult
    """
    d = data.march_madness_data
    if d is None:
        raise RuntimeError("Data not loaded — call load_all_data() first.")

    # 1. Load compact regular-season games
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

    # 2. Team IDs and index mapping
    team_ids = np.sort(
        np.unique(
            np.concatenate([games["WTeamID"].unique(), games["LTeamID"].unique()])
        )
    )
    team_to_idx: dict[int, int] = {int(tid): i for i, tid in enumerate(team_ids)}

    # 3. Conference index mapping
    season_conf = conf_all[conf_all["Season"] == season][["TeamID", "ConfAbbrev"]]
    conf_map: dict[int, str] = dict(
        zip(season_conf["TeamID"].astype(int), season_conf["ConfAbbrev"].astype(str))
    )

    # Collect unique conferences; append UNKNOWN as a fallback
    unique_confs = sorted(set(conf_map.values()))
    unknown_label = "UNKNOWN"
    if unknown_label not in unique_confs:
        unique_confs.append(unknown_label)
    conf_to_idx: dict[str, int] = {c: i for i, c in enumerate(unique_confs)}
    n_conferences = len(conf_to_idx)

    n_missing = 0
    conf_indices = np.empty(len(team_ids), dtype=np.int64)
    for i, tid in enumerate(team_ids):
        conf_abbrev = conf_map.get(int(tid))
        if conf_abbrev is None:
            n_missing += 1
            conf_abbrev = unknown_label
        conf_indices[i] = conf_to_idx[conf_abbrev]

    if n_missing > 0:
        logger.warning(
            "%d team(s) have no conference mapping for %s/%d — assigned UNKNOWN.",
            n_missing,
            gender,
            season,
        )

    logger.info(
        "Collaborative filtering — %s/%d: %d teams, %d conferences, %d games.",
        gender,
        season,
        len(team_ids),
        n_conferences,
        len(games),
    )

    # 4. Train
    engine = _TrainingEngine(
        embedding_dims=embedding_dims or list(_EMBEDDING_DIMS),
        device=device,
    )
    return engine.train(
        games=games,
        team_ids=team_ids,
        team_to_idx=team_to_idx,
        conf_indices=conf_indices,
        n_conferences=n_conferences,
        gender=gender,
        season=season,
    )


def train_all_collaborative_filtering(
    seasons: list[int],
    data: MarchMadnessData,
    genders: list[str] | None = None,
    embedding_dims: list[int] | None = None,
    device: str = "cpu",
) -> dict[tuple[str, int], CollaborativeFilteringResult]:
    """Train collaborative filtering models for multiple (gender, season) pairs.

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
    dict mapping ``(gender, season)`` → ``CollaborativeFilteringResult``
    """
    genders = genders or ["M", "W"]
    results: dict[tuple[str, int], CollaborativeFilteringResult] = {}

    for g in genders:
        for s in seasons:
            try:
                results[(g, s)] = train_collaborative_filtering(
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
    print(f"  Collaborative Filtering — {GENDER} {SEASON}")
    print(f"{'=' * 60}")

    result = train_collaborative_filtering(gender=GENDER, season=SEASON, data=loader)

    # Summary
    print(f"\n  Champion embedding dim (k): {result.champion_k}")
    print(f"  Training epochs:            {result.best_epoch}")
    print(f"  Train BCE:                  {result.train_bce:.6f}")
    print(f"  Val BCE:                    {result.val_bce:.6f}")
    print(f"  Train accuracy:             {result.train_accuracy:.4f}")
    print(f"  Val accuracy:               {result.val_accuracy:.4f}")
    print(f"  Observed cells:             {result.n_observed_cells}")
    print(f"  Matrix sparsity:            {result.matrix_sparsity:.1%}")

    pred = result.prediction_matrix
    off_diag = pred[~np.eye(pred.shape[0], dtype=bool)]
    print(f"\n  Prediction matrix shape:    {pred.shape}")
    print(f"  Off-diagonal mean:          {off_diag.mean():.4f}")
    print(f"  Off-diagonal std:           {off_diag.std():.4f}")
    print(f"  Off-diagonal min:           {off_diag.min():.4f}")
    print(f"  Off-diagonal max:           {off_diag.max():.4f}")

    # ---- Sanity checks ----------------------------------------------------
    _counts = [0, 0]  # [passed, failed]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        _counts[0 if condition else 1] += 1

    # 1. Diagonal ~ 0.5 (mean check; individual entries may deviate due to
    #    the model not architecturally enforcing P(i,i) = 0.5)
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
    _check("All predictions in (0, 1)", bool((pred > 0).all() and (pred < 1).all()))

    # 4. No NaN
    _check("No NaN in prediction matrix", bool(~np.isnan(pred).any()))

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
    expected_keys = {"cf_prob_a_wins", "cf_prob_b_wins", "cf_logit_diff"}
    _check(
        "get_prediction_features returns expected keys",
        set(features.keys()) == expected_keys,
    )

    # 7. Women's model
    print(f"\n  Training W/{SEASON} ...")
    result_w = train_collaborative_filtering(gender="W", season=SEASON, data=loader)
    _check(
        f"Women's model trains successfully (W/{SEASON})",
        result_w.prediction_matrix.shape[0] > 0,
        f"{result_w.prediction_matrix.shape[0]} teams, k={result_w.champion_k}, "
        f"val_bce={result_w.val_bce:.6f}",
    )

    # 8. Additional season
    print("\n  Training M/2022 ...")
    result_2022 = train_collaborative_filtering(gender="M", season=2022, data=loader)
    _check(
        "M/2022 model trains successfully",
        result_2022.prediction_matrix.shape[0] > 0,
        f"{result_2022.prediction_matrix.shape[0]} teams, k={result_2022.champion_k}",
    )

    print(f"\n{'=' * 60}")
    print(f"  Results: {_counts[0]} passed, {_counts[1]} failed")
    print(f"{'=' * 60}\n")

    sys.exit(0 if _counts[1] == 0 else 1)
