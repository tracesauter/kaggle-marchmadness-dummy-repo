"""Custom gradient boosted tree ensemble for Stage 2 tournament prediction.

Jointly predicts point differential, uncertainty (log-std of point differential),
and win probability (logit) using a composite loss that combines Gaussian
negative log-likelihood with Brier score.  PyTorch autograd computes per-
observation gradients which are then used as targets for sklearn decision trees
in a boosting loop.

Classes
-------
CompositeLoss
    Differentiable loss combining Gaussian NLL and Brier score.
LearnerRecord
    Immutable record storing a boosting-round learner and its z-score stats.
BaseTreeEstimator
    Initial decision tree that predicts point differential and enriches leaf
    nodes with log-std and win-logit statistics.
GradientBoostedTreeEnsemble
    Full ensemble: base estimator + iteratively added learners with weighted
    bootstrap, z-scored negative-gradient targets, and optional early stopping.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NAN_INDICATOR_THRESHOLD: float = 0.03  # Only add indicator if >3% NaN in train
_EPSILON: float = 1e-8
_WIN_RATE_CLIP: float = 1e-6  # Clip win rate away from 0/1 for logit stability


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------


class CompositeLoss(nn.Module):
    """Differentiable composite loss: Gaussian NLL + Brier score.

    Parameters
    ----------
    lambda_nll : float
        Weight on the Gaussian negative log-likelihood component.
    lambda_brier : float
        Weight on the Brier score component.
    """

    def __init__(self, lambda_nll: float = 1.0, lambda_brier: float = 1.0) -> None:
        super().__init__()
        self.lambda_nll = lambda_nll
        self.lambda_brier = lambda_brier
        self._log_2pi = math.log(2.0 * math.pi)

    def forward(
        self,
        predictions: torch.Tensor,
        y_point_diff: torch.Tensor,
        y_wins: torch.Tensor,
    ) -> torch.Tensor:
        """Compute composite loss.

        Parameters
        ----------
        predictions : Tensor, shape (N, 3)
            Column 0: predicted mean point differential (mu).
            Column 1: predicted log(std) of point differential.
            Column 2: logit for P(team A wins).
        y_point_diff : Tensor, shape (N,)
            Observed point differential (team A - team B).
        y_wins : Tensor, shape (N,)
            Binary indicator: 1 if team A won, 0 otherwise.

        Returns
        -------
        Tensor
            Scalar composite loss.
        """
        mu = predictions[:, 0]
        log_sigma = predictions[:, 1]
        logit = predictions[:, 2]

        # Gaussian NLL: 0.5*log(2*pi) + log(sigma) + 0.5*((y - mu)/sigma)^2
        # Using exp(2*log_sigma) for variance avoids squaring exp(log_sigma).
        nll = 0.5 * self._log_2pi + log_sigma + 0.5 * ((y_point_diff - mu) ** 2) * torch.exp(-2.0 * log_sigma)
        nll_mean = nll.mean()

        # Brier score: mean((sigmoid(logit) - y_wins)^2)
        prob = torch.sigmoid(logit)
        brier = ((prob - y_wins) ** 2).mean()

        return self.lambda_nll * nll_mean + self.lambda_brier * brier


# ---------------------------------------------------------------------------
# Learner record
# ---------------------------------------------------------------------------


class LearnerRecord(NamedTuple):
    """Immutable record for one boosting-round learner."""

    tree: DecisionTreeRegressor
    z_mean: np.ndarray  # shape (3,)
    z_std: np.ndarray   # shape (3,)


# ---------------------------------------------------------------------------
# Base tree estimator
# ---------------------------------------------------------------------------


class BaseTreeEstimator(BaseEstimator, RegressorMixin):
    """Initial tree estimator with enriched leaf-node statistics.

    Fits a decision tree on point differential, then for each leaf computes:
      - mean point differential
      - log(std of point differential)
      - logit derived from in-sample win rate

    Predict returns a (N, 3) array of [mean_diff, log_std, win_logit].
    """

    def __init__(self) -> None:
        self._tree: DecisionTreeRegressor | None = None
        self._stats_array: np.ndarray | None = None  # (n_nodes, 3)

    def fit(
        self,
        X: np.ndarray,
        y_point_diff: np.ndarray,
        y_wins: np.ndarray,
    ) -> BaseTreeEstimator:
        """Fit the base tree and compute per-leaf statistics.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Feature matrix.
        y_point_diff : ndarray, shape (N,)
            Observed point differential (team A - team B).
        y_wins : ndarray, shape (N,)
            Binary indicator: 1 if team A won.

        Returns
        -------
        self
        """
        self._tree = DecisionTreeRegressor(max_depth=7, min_samples_leaf=100)
        self._tree.fit(X, y_point_diff)

        leaf_ids = self._tree.apply(X)
        n_nodes = self._tree.tree_.node_count
        self._stats_array = np.zeros((n_nodes, 3), dtype=np.float64)

        for leaf_id in np.unique(leaf_ids):
            mask = leaf_ids == leaf_id
            diffs = y_point_diff[mask]
            wins = y_wins[mask]

            mean_diff = float(np.mean(diffs))
            std_diff = max(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 1.0, _EPSILON)
            log_std = math.log(std_diff)

            win_rate = float(np.clip(np.mean(wins), _WIN_RATE_CLIP, 1.0 - _WIN_RATE_CLIP))
            logit = math.log(win_rate) - math.log(1.0 - win_rate)

            self._stats_array[leaf_id, 0] = mean_diff
            self._stats_array[leaf_id, 1] = log_std
            self._stats_array[leaf_id, 2] = logit

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict (mean_diff, log_std, win_logit) for each row.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, 3)
        """
        leaf_ids = self._tree.apply(X)
        good_out = self._stats_array[leaf_ids]

        # trace todo
        num_rows = X.shape[0]
        naive_out = np.zeros((num_rows, 3), dtype=np.float64)
        naive_out[:, 0] = 0
        naive_out[:, 1] = np.log(14.0)
        naive_out[:, 2] = 0

        return 0.95 * good_out + 0.05 * naive_out


# ---------------------------------------------------------------------------
# Gradient boosted tree ensemble
# ---------------------------------------------------------------------------


class GradientBoostedTreeEnsemble(BaseEstimator, RegressorMixin):
    """Custom gradient boosted tree ensemble for tournament prediction.

    Jointly predicts point differential, log(std of point differential), and
    win-probability logit.  Uses a composite loss (Gaussian NLL + Brier) with
    PyTorch autograd for gradient computation.  Each boosting round:

    1. Forward pass on all training rows.
    2. Compute composite loss and backpropagate to get per-observation gradients.
    3. Compute observation weights (6-tier heuristic) on all rows.
    4. Weighted bootstrap resample indices.
    5. Extract, negate, and z-score gradients at bootstrapped indices.
    6. Fit a multi-output DecisionTreeRegressor on z-scored negative gradients.

    Parameters
    ----------
    n_estimators : int
        Maximum number of boosting rounds (learners to add).
    max_depth : int
        Maximum depth for each boosting-round tree.
    min_samples_leaf : int
        Minimum samples per leaf for each boosting-round tree.
    learning_rate : float
        Shrinkage factor applied to each learner's contribution.
    lambda_nll : float
        Weight on the Gaussian NLL loss component.
    lambda_brier : float
        Weight on the Brier score loss component.
    max_features_frac : float or None
        Fraction of features to consider at each split.  If None, defaults to
        sqrt(n_features) / n_features.
    random_state : int
        Seed for reproducibility (bootstrap sampling and tree randomness).
    patience : int
        Early stopping patience (number of rounds without val improvement).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        min_samples_leaf: int = 20,
        learning_rate: float = 0.1,
        lambda_nll: float = 1.0,
        lambda_brier: float = 1.0,
        max_features_frac: float | None = None,
        random_state: int = 42,
        patience: int = 10,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.lambda_nll = lambda_nll
        self.lambda_brier = lambda_brier
        self.max_features_frac = max_features_frac
        self.random_state = random_state
        self.patience = patience

        # Fitted state
        self._base_estimator: BaseTreeEstimator | None = None
        self._learners: list[LearnerRecord] = []
        self._loss_fn: CompositeLoss | None = None
        self._col_medians: np.ndarray | None = None
        self._nan_indicator_col_indices: list[int] = []
        self._n_original_features: int = 0
        self._best_n_estimators: int | None = None
        self._train_losses: list[float] = []
        self._val_losses: list[float] = []

    # ------------------------------------------------------------------
    # NaN handling
    # ------------------------------------------------------------------

    def _impute_fit(self, X: np.ndarray) -> np.ndarray:
        """Fit NaN imputation on training data and transform.

        Computes column medians for ALL columns.  Creates binary indicator
        columns only for features where >3% of training rows are NaN (to
        avoid inflating the feature space with useless indicators).

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, D + K) where K is the number of indicator columns.
        """
        self._n_original_features = X.shape[1]
        self._col_medians = np.nanmedian(X, axis=0)

        # Replace any column median that is itself NaN (fully-NaN column) with 0.
        nan_median_mask = np.isnan(self._col_medians)
        self._col_medians[nan_median_mask] = 0.0

        # Identify columns exceeding the NaN threshold in training data.
        nan_rates = np.isnan(X).mean(axis=0)
        self._nan_indicator_col_indices = list(
            np.where(nan_rates > _NAN_INDICATOR_THRESHOLD)[0]
        )

        if self._nan_indicator_col_indices:
            logger.info(
                "NaN imputation: %d columns exceed %.0f%% NaN threshold → adding indicators",
                len(self._nan_indicator_col_indices),
                _NAN_INDICATOR_THRESHOLD * 100,
            )

        return self._impute_transform(X)

    def _impute_transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted NaN imputation.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, D + K)
        """
        X_filled = np.where(np.isnan(X), self._col_medians[np.newaxis, :], X)

        if self._nan_indicator_col_indices:
            indicators = np.isnan(X[:, self._nan_indicator_col_indices]).astype(np.float64)
            return np.hstack([X_filled, indicators])

        return X_filled

    # ------------------------------------------------------------------
    # Internal prediction (on already-imputed data)
    # ------------------------------------------------------------------

    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Predict with the full ensemble on imputed data.

        Parameters
        ----------
        X : ndarray, shape (N, D + K)

        Returns
        -------
        ndarray, shape (N, 3)
        """
        result = self._base_estimator.predict(X).copy()
        for learner in self._learners:
            z_pred = learner.tree.predict(X)
            # Un-z-score: original_scale = z_pred * z_std + z_mean
            result += self.learning_rate * (z_pred * learner.z_std + learner.z_mean)
        return result

    # ------------------------------------------------------------------
    # Observation weight computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_weights(
        pred_diff: np.ndarray,
        actual_diff: np.ndarray,
        pred_logit: np.ndarray,
        actual_wins: np.ndarray,
    ) -> np.ndarray:
        """Compute per-observation bootstrap weights (6-tier heuristic).

        Parameters
        ----------
        pred_diff : ndarray, shape (N,)
            Predicted point differential from current ensemble.
        actual_diff : ndarray, shape (N,)
            Observed point differential.
        pred_logit : ndarray, shape (N,)
            Predicted win logit from current ensemble.
        actual_wins : ndarray, shape (N,)
            Binary outcome.

        Returns
        -------
        ndarray, shape (N,)
            Sampling weights (not normalized).
        """
        abs_error = np.abs(pred_diff - actual_diff)
        pred_winner = (pred_logit > 0.0).astype(np.int32)
        actual_winner = actual_wins.astype(np.int32)
        misclassify = pred_winner != actual_winner

        big_error = abs_error > 25.0
        mid_error = (abs_error > 15.0) & ~big_error

        # trace todo
        # weights = np.ones(len(pred_diff), dtype=np.float64)
        # weights[big_error & misclassify] = 1.45
        # weights[big_error & ~misclassify] = 1.30
        # weights[mid_error & misclassify] = 1.30
        # weights[mid_error & ~misclassify] = 1.15
        # weights[~big_error & ~mid_error & misclassify] = 1.15
        weights = np.ones(len(pred_diff), dtype=np.float64)
        weights[big_error & misclassify] = 2.25
        weights[big_error & ~misclassify] = 1.8
        weights[mid_error & misclassify] = 1.8
        weights[mid_error & ~misclassify] = 1.4
        weights[~big_error & ~mid_error & misclassify] = 1.4
        # ~big_error & ~mid_error & ~misclassify stays 1.0

        return weights

    # ------------------------------------------------------------------
    # Loss evaluation helper (no grad)
    # ------------------------------------------------------------------

    def _evaluate_loss(
        self,
        X: np.ndarray,
        y_point_diff: np.ndarray,
        y_wins: np.ndarray,
    ) -> float:
        """Evaluate composite loss on given data (no gradient tracking).

        Parameters
        ----------
        X : ndarray, shape (N, D+K)
            Already-imputed feature matrix.
        y_point_diff, y_wins : ndarray, shape (N,)

        Returns
        -------
        float
        """
        preds = self._predict_raw(X)
        with torch.no_grad():
            preds_t = torch.tensor(preds, dtype=torch.float64)
            y_diff_t = torch.tensor(y_point_diff, dtype=torch.float64)
            y_wins_t = torch.tensor(y_wins, dtype=torch.float64)
            return float(self._loss_fn(preds_t, y_diff_t, y_wins_t).item())

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y_point_diff: np.ndarray,
        y_wins: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val_point_diff: np.ndarray | None = None,
        y_val_wins: np.ndarray | None = None,
        n_original_rows: int | None = None,
    ) -> GradientBoostedTreeEnsemble:
        """Fit the ensemble.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Training feature matrix (may contain NaN).  If augmented with A/B
            swaps, the first ``n_original_rows`` rows are the canonical
            orientation and the remaining rows are their swapped counterparts
            (in the same order).
        y_point_diff : ndarray, shape (N,)
            Observed point differential (team A - team B).
        y_wins : ndarray, shape (N,)
            Binary indicator: 1 if team A won.
        X_val, y_val_point_diff, y_val_wins : optional
            Validation data for early stopping.  If provided, training stops
            after ``patience`` rounds without improvement in validation loss.
        n_original_rows : int or None
            If the training data was augmented with A/B swaps, set this to the
            number of original (canonical) rows.  The bootstrap will then
            sample at the *game* level — selecting indices from [0, n_original)
            and including both the canonical and swapped row for each selected
            game.  If None, standard row-level bootstrap is used.

        Returns
        -------
        self
        """
        has_val = X_val is not None and y_val_point_diff is not None and y_val_wins is not None

        # Impute NaN
        X_train = self._impute_fit(X)
        X_v = self._impute_transform(X_val) if has_val else None

        N = X_train.shape[0]
        n_features = X_train.shape[1]

        # Augmentation-aware bootstrap setup
        if n_original_rows is not None:
            assert N == 2 * n_original_rows, (
                f"n_original_rows={n_original_rows} but X has {N} rows "
                f"(expected {2 * n_original_rows})"
            )
            n_games = n_original_rows
            logger.info(
                "Game-level bootstrap enabled: %d games (2×%d rows)",
                n_games, n_games,
            )
        else:
            n_games = None

        # Compute max_features for learner trees
        if self.max_features_frac is not None:
            max_features = max(1, int(self.max_features_frac * n_features))
        else:
            max_features = max(1, int(math.sqrt(n_features)))

        logger.info(
            "Fitting GBT ensemble: n_estimators=%d, max_depth=%d, "
            "min_samples_leaf=%d, lr=%.4f, max_features=%d/%d, "
            "lambda_nll=%.2f, lambda_brier=%.2f",
            self.n_estimators, self.max_depth, self.min_samples_leaf,
            self.learning_rate, max_features, n_features,
            self.lambda_nll, self.lambda_brier,
        )

        # Fit base estimator
        self._base_estimator = BaseTreeEstimator()
        self._base_estimator.fit(X_train, y_point_diff, y_wins)
        self._learners = []
        self._train_losses = []
        self._val_losses = []

        # Create loss function
        self._loss_fn = CompositeLoss(self.lambda_nll, self.lambda_brier)

        # Initialize RNG
        rng = np.random.RandomState(self.random_state)

        # Pre-convert targets to tensors (reused every round)
        y_diff_t = torch.tensor(y_point_diff, dtype=torch.float64)
        y_wins_t = torch.tensor(y_wins, dtype=torch.float64)

        # Early stopping state
        best_val_loss = float("inf")
        best_n = 0
        patience_counter = 0
        prev_train_loss = float("inf")

        for i in range(self.n_estimators):
            # --- Forward pass on ALL training rows ---
            preds = self._predict_raw(X_train)
            preds_t = torch.tensor(preds, dtype=torch.float64, requires_grad=True)

            # --- Compute loss on full batch ---
            loss = self._loss_fn(preds_t, y_diff_t, y_wins_t)
            train_loss = float(loss.item())
            self._train_losses.append(train_loss)

            # --- Backpropagate to get per-observation gradients ---
            # loss is a mean over N samples, so .grad contains d(mean_loss)/d(pred_i)
            # = (1/N) * d(loss_i)/d(pred_i).  Multiply by N to recover per-observation
            # gradients, which is the standard gradient boosting pseudo-residual.
            loss.backward()
            full_grads = preds_t.grad.detach().numpy().copy() * N  # (N, 3)

            ground_truth_point_diff = y_point_diff
            model_pred_point_diff = preds[:, 0]
            # if model prediction is too low, subtract 0.15 from the point_diff gradient (equivalent to adding an MAE component to the loss) to encourage more aggressive correction of underestimates.
            underest_mask = model_pred_point_diff < ground_truth_point_diff
            full_grads[underest_mask, 0] -= 0.15
            # if model prediction is too high, add 0.15 to the point_diff gradient to encourage more aggressive correction of overestimates.
            overest_mask = model_pred_point_diff > ground_truth_point_diff
            full_grads[overest_mask, 0] += 0.15

            # --- Compute observation weights ---
            # When using game-level bootstrap, compute weights on canonical
            # rows only (first n_games rows) to avoid double-counting.
            if n_games is not None:
                weights = self._compute_weights(
                    preds[:n_games, 0], y_point_diff[:n_games],
                    preds[:n_games, 2], y_wins[:n_games],
                )
            else:
                weights = self._compute_weights(
                    preds[:, 0], y_point_diff, preds[:, 2], y_wins,
                )

            # --- Weighted bootstrap ---
            if n_games is not None:
                # Game-level bootstrap: sample game indices from [0, n_games),
                # then include both canonical (i) and swapped (i + n_games).
                probs = weights / weights.sum()
                game_idx = rng.choice(n_games, size=n_games, replace=True, p=probs)
                boot_idx = np.concatenate([game_idx, game_idx + n_games])
            else:
                probs = weights / weights.sum()
                boot_idx = rng.choice(N, size=N, replace=True, p=probs)

            # --- Extract gradients at bootstrapped indices, negate ---
            neg_grads = -full_grads[boot_idx]  # (2*n_games, 3) or (N, 3)

            # --- Z-score each column ---
            z_mean = neg_grads.mean(axis=0)  # (3,)
            z_std = np.maximum(neg_grads.std(axis=0), _EPSILON)  # (3,)
            z_neg_grads = (neg_grads - z_mean) / z_std

            # --- Fit learner tree on bootstrapped rows ---
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                random_state=rng.randint(0, 2**31),
            )
            tree.fit(X_train[boot_idx], z_neg_grads)

            self._learners.append(LearnerRecord(tree=tree, z_mean=z_mean, z_std=z_std))

            # --- Validation loss ---
            val_loss = None
            if has_val:
                model_pred = self._predict_raw(X_v) # (N_val, 3) col1 = E[point_diff], col2 = log_std, col3 = win_logit
                distribution_implied_win_prob = norm.cdf(model_pred[:, 0] / np.maximum(np.exp(model_pred[:, 1]), _EPSILON))
                logit_implied_win_prob = 1.0 / (1.0 + np.exp(-model_pred[:, 2]))
                ensemble_win_prob = 0.5 * distribution_implied_win_prob + 0.5 * logit_implied_win_prob # shaped (N_val,)
                ground_truth_win_prob = y_val_wins
                distribution_brier = float(np.mean((distribution_implied_win_prob - ground_truth_win_prob) ** 2))
                logit_brier = float(np.mean((logit_implied_win_prob - ground_truth_win_prob) ** 2))
                min_brier = min(distribution_brier, logit_brier)
                max_brier = max(distribution_brier, logit_brier)
                ensemble_brier = float(np.mean((ensemble_win_prob - ground_truth_win_prob) ** 2))
                # hybrid_brier = 0.5 * ensemble_brier + 0.5 * min_brier
                hybrid_brier = 0.5 * ensemble_brier + 0.5 * max_brier
                val_loss = hybrid_brier  # Use hybrid Brier as validation loss for early stopping
                self._val_losses.append(val_loss)

                # trace todo
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_n = i + 1  # 1-indexed count of learners
                    patience_counter = 0
                else:
                    patience_counter += 1

            # --- Logging ---
            round_num = i + 1
            if round_num == 1 or round_num % 10 == 0 or round_num == self.n_estimators:
                msg = f"Round {round_num:>4d}/{self.n_estimators} — train_loss: {train_loss:.6f}"
                if val_loss is not None:
                    msg += f" | val_loss: {val_loss:.6f} (best: {best_val_loss:.6f} @ round {best_n})"
                logger.info(msg)

            # --- Train loss monotonicity warning ---
            if train_loss > prev_train_loss * 1.05:
                logger.warning(
                    "Round %d: train loss increased >5%% (%.6f → %.6f). "
                    "Check gradient flow / un-z-scoring.",
                    round_num, prev_train_loss, train_loss,
                )
            prev_train_loss = train_loss

            # --- Early stopping ---
            if has_val and patience_counter >= self.patience:
                logger.info(
                    "Early stopping at round %d (patience=%d). "
                    "Best val_loss=%.6f at round %d.",
                    round_num, self.patience, best_val_loss, best_n,
                )
                # Trim learners to best checkpoint
                self._learners = self._learners[:best_n]
                self._train_losses = self._train_losses[:best_n]
                self._val_losses = self._val_losses[:best_n]
                break

        if has_val:
            self._best_n_estimators = best_n
        else:
            self._best_n_estimators = len(self._learners)

        logger.info(
            "Fit complete: %d learners. best_n_estimators=%d",
            len(self._learners), self._best_n_estimators,
        )
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict (mean_diff, log_std, win_logit) for each row.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Feature matrix (may contain NaN).

        Returns
        -------
        ndarray, shape (N, 3)
        """
        X_imp = self._impute_transform(X)
        return self._predict_raw(X_imp)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict with derived probabilities.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Feature matrix (may contain NaN).

        Returns
        -------
        ndarray, shape (N, 4)
            Column 0: expected point differential (mu).
            Column 1: log(std) of point differential.
            Column 2: P(team A wins) from normal CDF — Phi(mu / sigma).
            Column 3: P(team A wins) from sigmoid of logit.
        """
        raw = self.predict(X)  # (N, 3)
        mu = raw[:, 0]
        log_sigma = raw[:, 1]
        sigma = np.exp(log_sigma)

        # P(diff > 0) under N(mu, sigma^2) = Phi(mu / sigma)
        p_normal = norm.cdf(mu / np.maximum(sigma, _EPSILON))

        # P(A wins) from logit
        p_logit = 1.0 / (1.0 + np.exp(-raw[:, 2]))

        return np.column_stack([mu, log_sigma, p_normal, p_logit])
