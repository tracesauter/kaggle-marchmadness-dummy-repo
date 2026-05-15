"""Franken-Normal gradient boosted tree ensemble for Stage 2 tournament prediction.

Jointly predicts point differential location (mu), upper log-std (log_sigma_u),
and lower log-std (log_sigma_d) using the Franken-Normal distribution.  The
Franken-Normal stitches the left half of N(mu, sigma_d^2) with the right half
of N(mu, sigma_u^2), allowing asymmetric uncertainty.

Trained with composite L1-style quantile penalties on {0.10, 0.25, 0.50, 0.75,
0.90} through the Franken-Normal inverse CDF.  PyTorch autograd computes
per-observation gradients (using the analytical backward from
QuantilePenaltyFunction), which are then used as targets for sklearn decision
trees in a boosting loop.

Classes
-------
FrankenNormalBaseEstimator
    Initial decision tree that predicts point differential; outputs are
    (0.9 * leaf_mean, log(14), log(14)).
FrankenNormalQuantileGBT
    Full ensemble: base estimator + iteratively added learners with weighted
    bootstrap, z-scored negative-gradient targets, and optional early stopping
    on composite quantile loss.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor

from src.stage_2_models.franken_normal_mlp.model import (
    CompositeQuantileLoss,
    franken_normal_win_prob_np,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NAN_INDICATOR_THRESHOLD: float = 0.03  # Only add indicator if >3% NaN in train
_EPSILON: float = 1e-8
_INIT_LOG_SIGMA: float = math.log(14.0)  # ~2.64, wider initial uncertainty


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


class FrankenNormalBaseEstimator(BaseEstimator, RegressorMixin):
    """Initial tree estimator for the Franken-Normal ensemble.

    Fits a decision tree on point differential.  Predict returns (N, 3):
      - Column 0: 0.9 * leaf mean point differential
      - Column 1: log(14)  (initial log_sigma_u)
      - Column 2: log(14)  (initial log_sigma_d)

    The 0.9 shrinkage on mu leaves room for the boosting rounds to refine,
    while sigma_u and sigma_d start at log(14) — a wide initial uncertainty
    (~14 points, wider than typical game std) that gives ample room for the
    boosting rounds to explore rather than starting near a shallow minimum.
    """

    def __init__(self) -> None:
        self._tree: DecisionTreeRegressor | None = None
        self._leaf_mu: np.ndarray | None = None  # (n_nodes,)

    def fit(
        self,
        X: np.ndarray,
        y_point_diff: np.ndarray,
        y_wins: np.ndarray,
    ) -> FrankenNormalBaseEstimator:
        """Fit the base tree.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Feature matrix.
        y_point_diff : ndarray, shape (N,)
            Observed point differential (team A - team B).
        y_wins : ndarray, shape (N,)
            Binary indicator: 1 if team A won.  Not used directly but kept
            for API consistency with the ensemble's fit call.

        Returns
        -------
        self
        """
        self._tree = DecisionTreeRegressor(max_depth=7, min_samples_leaf=100)
        self._tree.fit(X, y_point_diff)

        leaf_ids = self._tree.apply(X)
        n_nodes = self._tree.tree_.node_count
        self._leaf_mu = np.zeros(n_nodes, dtype=np.float64)

        for leaf_id in np.unique(leaf_ids):
            mask = leaf_ids == leaf_id
            self._leaf_mu[leaf_id] = float(np.mean(y_point_diff[mask]))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict (mu, log_sigma_u, log_sigma_d) for each row.

        Parameters
        ----------
        X : ndarray, shape (N, D)

        Returns
        -------
        ndarray, shape (N, 3)
        """
        leaf_ids = self._tree.apply(X)
        N = X.shape[0]

        out = np.empty((N, 3), dtype=np.float64)
        out[:, 0] = 0.9 * self._leaf_mu[leaf_ids]
        out[:, 1] = _INIT_LOG_SIGMA
        out[:, 2] = _INIT_LOG_SIGMA

        return out


# ---------------------------------------------------------------------------
# Franken-Normal quantile gradient boosted tree ensemble
# ---------------------------------------------------------------------------


class FrankenNormalQuantileGBT(BaseEstimator, RegressorMixin):
    """Custom gradient boosted tree ensemble using the Franken-Normal distribution.

    Jointly predicts point differential location (mu), upper log-std
    (log_sigma_u), and lower log-std (log_sigma_d).  Trained with composite
    L1-style quantile penalties on the Franken-Normal inverse CDF at quantiles
    {0.10, 0.25, 0.50, 0.75, 0.90}.

    Each boosting round:
    1. Forward pass on all training rows.
    2. Compute gradients via PyTorch autograd (QuantilePenaltyFunction provides
       analytical backward through the autograd machinery).
    3. Compute observation weights (6-tier heuristic).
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
    quantiles : tuple[float, ...]
        Target quantiles for the composite pinball loss.
    quantile_weights : tuple[float, ...] or None
        Per-quantile weights.  If None, equal weighting.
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
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
        quantile_weights: tuple[float, ...] | None = None,
        max_features_frac: float | None = None,
        random_state: int = 42,
        patience: int = 10,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.quantiles = quantiles
        self.quantile_weights = quantile_weights
        self.max_features_frac = max_features_frac
        self.random_state = random_state
        self.patience = patience

        # Fitted state
        self._base_estimator: FrankenNormalBaseEstimator | None = None
        self._learners: list[LearnerRecord] = []
        self._loss_fn: CompositeQuantileLoss | None = None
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
        columns only for features where >3% of training rows are NaN.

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
            Column 0: mu, Column 1: log_sigma_u, Column 2: log_sigma_d.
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
        pred_mu: np.ndarray,
        actual_diff: np.ndarray,
        actual_wins: np.ndarray,
    ) -> np.ndarray:
        """Compute per-observation bootstrap weights (6-tier heuristic).

        Parameters
        ----------
        pred_mu : ndarray, shape (N,)
            Predicted point differential (mu) from current ensemble.
        actual_diff : ndarray, shape (N,)
            Observed point differential.
        actual_wins : ndarray, shape (N,)
            Binary outcome.

        Returns
        -------
        ndarray, shape (N,)
            Sampling weights (not normalized).
        """
        abs_error = np.abs(pred_mu - actual_diff)
        # Use mu > 0 as win prediction (since mu is the median point diff)
        pred_winner = (pred_mu > 0.0).astype(np.int32)
        actual_winner = actual_wins.astype(np.int32)
        misclassify = pred_winner != actual_winner

        big_error = abs_error > 25.0
        mid_error = (abs_error > 15.0) & ~big_error

        weights = np.ones(len(pred_mu), dtype=np.float64)
        weights[big_error & misclassify] = 2.25
        weights[big_error & ~misclassify] = 1.8
        weights[mid_error & misclassify] = 1.8
        weights[mid_error & ~misclassify] = 1.4
        weights[~big_error & ~mid_error & misclassify] = 1.4
        # ~big_error & ~mid_error & ~misclassify stays 1.0

        return weights

    # ------------------------------------------------------------------
    # Loss evaluation helpers
    # ------------------------------------------------------------------

    def _evaluate_quantile_loss(
        self,
        preds: np.ndarray,
        y_point_diff: np.ndarray,
    ) -> float:
        """Evaluate composite quantile loss on given predictions.

        Parameters
        ----------
        preds : ndarray, shape (N, 3)
            Column 0: mu, Column 1: log_sigma_u, Column 2: log_sigma_d.
        y_point_diff : ndarray, shape (N,)

        Returns
        -------
        float
        """
        with torch.no_grad():
            mu_t = torch.tensor(preds[:, 0], dtype=torch.float64)
            log_su_t = torch.tensor(preds[:, 1], dtype=torch.float64)
            log_sd_t = torch.tensor(preds[:, 2], dtype=torch.float64)
            y_t = torch.tensor(y_point_diff, dtype=torch.float64)
            return float(self._loss_fn(mu_t, log_su_t, log_sd_t, y_t).item())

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
    ) -> FrankenNormalQuantileGBT:
        """Fit the ensemble.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Training feature matrix (may contain NaN).  If augmented with A/B
            swaps, the first ``n_original_rows`` rows are the canonical
            orientation and the remaining rows are their swapped counterparts.
        y_point_diff : ndarray, shape (N,)
            Observed point differential (team A - team B).
        y_wins : ndarray, shape (N,)
            Binary indicator: 1 if team A won.
        X_val, y_val_point_diff, y_val_wins : optional
            Validation data for early stopping.  If provided, training stops
            after ``patience`` rounds without improvement in validation
            composite quantile loss.
        n_original_rows : int or None
            If augmented with A/B swaps, the number of canonical rows.
            Enables game-level bootstrap.

        Returns
        -------
        self
        """
        has_val = (
            X_val is not None
            and y_val_point_diff is not None
            and y_val_wins is not None
        )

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
            "Fitting Franken-Normal quantile GBT: n_estimators=%d, max_depth=%d, "
            "min_samples_leaf=%d, lr=%.4f, max_features=%d/%d, "
            "quantiles=%s",
            self.n_estimators, self.max_depth, self.min_samples_leaf,
            self.learning_rate, max_features, n_features,
            self.quantiles,
        )

        # Fit base estimator
        self._base_estimator = FrankenNormalBaseEstimator()
        self._base_estimator.fit(X_train, y_point_diff, y_wins)
        self._learners = []
        self._train_losses = []
        self._val_losses = []

        # Create loss function
        self._loss_fn = CompositeQuantileLoss(
            quantiles=self.quantiles,
            weights=self.quantile_weights,
        )

        # Initialize RNG
        rng = np.random.RandomState(self.random_state)

        # Pre-convert target to tensor (reused every round)
        y_diff_t = torch.tensor(y_point_diff, dtype=torch.float64)

        # Early stopping state
        best_val_loss = float("inf")
        best_n = 0
        patience_counter = 0
        prev_train_loss = float("inf")

        for i in range(self.n_estimators):
            # --- Forward pass on ALL training rows ---
            preds = self._predict_raw(X_train)

            # --- Compute train loss (composite quantile loss) ---
            train_loss = self._evaluate_quantile_loss(preds, y_point_diff)
            self._train_losses.append(train_loss)

            # --- Compute gradients via PyTorch autograd ---
            preds_t = torch.tensor(preds, dtype=torch.float64, requires_grad=True)

            # CompositeQuantileLoss takes (mu, log_sigma_u, log_sigma_d, y)
            # Slicing creates views — gradients flow back to preds_t
            loss = self._loss_fn(preds_t[:, 0], preds_t[:, 1], preds_t[:, 2], y_diff_t)
            loss.backward()

            # loss is a mean over N samples, so .grad contains d(mean_loss)/d(pred_i).
            # Multiply by N to recover per-observation gradients.
            full_grads = preds_t.grad.detach().numpy().copy() * N  # (N, 3)

            # --- Compute observation weights ---
            if n_games is not None:
                weights = self._compute_weights(
                    preds[:n_games, 0], y_point_diff[:n_games],
                    y_wins[:n_games],
                )
            else:
                weights = self._compute_weights(
                    preds[:, 0], y_point_diff, y_wins,
                )

            # --- Weighted bootstrap ---
            if n_games is not None:
                probs = weights / weights.sum()
                game_idx = rng.choice(n_games, size=n_games, replace=True, p=probs)
                boot_idx = np.concatenate([game_idx, game_idx + n_games])
            else:
                probs = weights / weights.sum()
                boot_idx = rng.choice(N, size=N, replace=True, p=probs)

            # --- Extract gradients at bootstrapped indices, negate ---
            neg_grads = -full_grads[boot_idx]

            # --- Z-score each column independently ---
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

            self._learners.append(
                LearnerRecord(tree=tree, z_mean=z_mean, z_std=z_std)
            )

            # --- Validation loss (composite quantile loss for early stopping) ---
            val_loss = None
            val_brier = None
            if has_val:
                val_preds = self._predict_raw(X_v)

                # Primary: composite quantile loss (drives early stopping)
                val_loss = self._evaluate_quantile_loss(val_preds, y_val_point_diff)
                self._val_losses.append(val_loss)

                # Secondary: Brier score (tracked for reporting only)
                win_prob = franken_normal_win_prob_np(
                    val_preds[:, 0], val_preds[:, 1], val_preds[:, 2],
                )
                val_brier = float(np.mean((win_prob - y_val_wins) ** 2))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_n = i + 1  # 1-indexed count of learners
                    patience_counter = 0
                else:
                    patience_counter += 1

            # --- Logging ---
            round_num = i + 1
            if round_num == 1 or round_num % 10 == 0 or round_num == self.n_estimators:
                msg = (
                    f"Round {round_num:>4d}/{self.n_estimators}"
                    f" — train_qloss: {train_loss:.6f}"
                )
                if val_loss is not None:
                    msg += (
                        f" | val_qloss: {val_loss:.6f}"
                        f" (best: {best_val_loss:.6f} @ round {best_n})"
                    )
                if val_brier is not None:
                    msg += f" | val_brier: {val_brier:.6f}"
                logger.info(msg)

            # --- Train loss monotonicity warning ---
            if train_loss > prev_train_loss * 1.05:
                logger.warning(
                    "Round %d: train loss increased >5%% (%.6f → %.6f). "
                    "Check gradient computation.",
                    round_num, prev_train_loss, train_loss,
                )
            prev_train_loss = train_loss

            # --- Early stopping ---
            if has_val and patience_counter >= self.patience:
                logger.info(
                    "Early stopping at round %d (patience=%d). "
                    "Best val_qloss=%.6f at round %d.",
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
        """Predict (mu, log_sigma_u, log_sigma_d) for each row.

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
        """Predict with derived win probability.

        Parameters
        ----------
        X : ndarray, shape (N, D)
            Feature matrix (may contain NaN).

        Returns
        -------
        ndarray, shape (N, 4)
            Column 0: mu (point differential location / median).
            Column 1: log_sigma_u (upper log-std).
            Column 2: log_sigma_d (lower log-std).
            Column 3: P(team A wins) from Franken-Normal CDF.
        """
        raw = self.predict(X)  # (N, 3)
        p_win = franken_normal_win_prob_np(raw[:, 0], raw[:, 1], raw[:, 2])
        return np.column_stack([raw[:, 0], raw[:, 1], raw[:, 2], p_win])
