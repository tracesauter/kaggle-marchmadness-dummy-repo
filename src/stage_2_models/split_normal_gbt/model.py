"""Split-normal gradient boosted tree ensemble for Stage 2 tournament prediction.

Jointly predicts point differential location (mu), upper log-std (log_sigma_u),
and lower log-std (log_sigma_d) using a split-normal (two-piece normal)
distribution.  The split-normal stitches the right half of N(mu, sigma_u^2)
with the left half of N(mu, sigma_d^2), allowing asymmetric uncertainty.

Win probability P(X > 0) is implied by the distribution CDF rather than a
separate logit head.  Analytical gradients replace PyTorch autograd.

Classes
-------
LearnerRecord
    Immutable record storing a boosting-round learner and its z-score stats.
SplitNormalBaseEstimator
    Initial decision tree that predicts point differential; outputs are
    (0.9 * leaf_mean, log(12), log(12)).
SplitNormalGBTEnsemble
    Full ensemble: base estimator + iteratively added learners with weighted
    bootstrap, z-scored negative-gradient targets, and optional early stopping.
"""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NAN_INDICATOR_THRESHOLD: float = 0.03  # Only add indicator if >3% NaN in train
_EPSILON: float = 1e-8
_Z_CLIP: float = 10.0  # Clip mu/sigma ratio for numerical safety in norm.cdf


# ---------------------------------------------------------------------------
# Split-normal win probability
# ---------------------------------------------------------------------------


def split_normal_win_prob(
    mu: np.ndarray,
    sigma_u: np.ndarray,
    sigma_d: np.ndarray,
) -> np.ndarray:
    """Compute P(X > 0) under the split-normal distribution.

    The split-normal uses sigma_u for x >= mu and sigma_d for x < mu.

    When mu >= 0, zero falls on the left (sigma_d) side:
        P(X > 0) = Phi(mu / sigma_d)
    When mu < 0, zero falls on the right (sigma_u) side:
        P(X > 0) = Phi(mu / sigma_u)

    Parameters
    ----------
    mu : ndarray, shape (N,)
        Location parameter (median of the distribution).
    sigma_u : ndarray, shape (N,)
        Upper (right-side) standard deviation.
    sigma_d : ndarray, shape (N,)
        Lower (left-side) standard deviation.

    Returns
    -------
    ndarray, shape (N,)
        Win probabilities in (0, 1).
    """
    sigma_u_safe = np.maximum(sigma_u, _EPSILON)
    sigma_d_safe = np.maximum(sigma_d, _EPSILON)

    z = np.where(
        mu >= 0,
        mu / sigma_d_safe,
        mu / sigma_u_safe,
    )
    z = np.clip(z, -_Z_CLIP, _Z_CLIP)
    return norm.cdf(z)


# ---------------------------------------------------------------------------
# Learner record (reused from custom_tree_ensemble)
# ---------------------------------------------------------------------------


class LearnerRecord(NamedTuple):
    """Immutable record for one boosting-round learner."""

    tree: DecisionTreeRegressor
    z_mean: np.ndarray  # shape (3,)
    z_std: np.ndarray   # shape (3,)


# ---------------------------------------------------------------------------
# Base tree estimator
# ---------------------------------------------------------------------------

_INIT_LOG_SIGMA: float = math.log(12.0)


class SplitNormalBaseEstimator(BaseEstimator, RegressorMixin):
    """Initial tree estimator for the split-normal ensemble.

    Fits a decision tree on point differential.  Predict returns (N, 3):
      - Column 0: 0.9 * leaf mean point differential
      - Column 1: log(12)  (initial log_sigma_u)
      - Column 2: log(12)  (initial log_sigma_d)

    The 0.9 shrinkage on mu leaves room for the boosting rounds to refine,
    while sigma_u and sigma_d start at a reasonable neutral value (~12 points,
    typical college basketball game std).
    """

    def __init__(self) -> None:
        self._tree: DecisionTreeRegressor | None = None
        self._leaf_mu: np.ndarray | None = None  # (n_nodes,)

    def fit(
        self,
        X: np.ndarray,
        y_point_diff: np.ndarray,
        y_wins: np.ndarray,
    ) -> SplitNormalBaseEstimator:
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
# Split-normal gradient boosted tree ensemble
# ---------------------------------------------------------------------------


class SplitNormalGBTEnsemble(BaseEstimator, RegressorMixin):
    """Custom gradient boosted tree ensemble using a split-normal distribution.

    Jointly predicts point differential location (mu), upper log-std
    (log_sigma_u), and lower log-std (log_sigma_d).  The loss is the
    split-normal NLL plus an L1 penalty on the median (mu).

    Each boosting round:
    1. Forward pass on all training rows.
    2. Compute analytical gradients of NLL + L1 penalty.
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
    lambda_l1 : float
        L1 penalty strength on the median (mu).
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
        lambda_l1: float = 0.5,
        max_features_frac: float | None = None,
        random_state: int = 42,
        patience: int = 10,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.lambda_l1 = lambda_l1
        self.max_features_frac = max_features_frac
        self.random_state = random_state
        self.patience = patience

        # Fitted state
        self._base_estimator: SplitNormalBaseEstimator | None = None
        self._learners: list[LearnerRecord] = []
        self._col_medians: np.ndarray | None = None
        self._nan_indicator_col_indices: list[int] = []
        self._n_original_features: int = 0
        self._best_n_estimators: int | None = None
        self._train_losses: list[float] = []
        self._val_losses: list[float] = []

    # ------------------------------------------------------------------
    # NaN handling (identical to GradientBoostedTreeEnsemble)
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
    # Analytical gradient computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_analytical_gradients(
        preds: np.ndarray,
        y_point_diff: np.ndarray,
        lambda_l1: float,
    ) -> np.ndarray:
        """Compute per-observation gradients of split-normal NLL + L1 penalty.

        Parameters
        ----------
        preds : ndarray, shape (N, 3)
            Column 0: mu, Column 1: log_sigma_u, Column 2: log_sigma_d.
        y_point_diff : ndarray, shape (N,)
            Observed point differential.
        lambda_l1 : float
            L1 penalty strength on mu.

        Returns
        -------
        ndarray, shape (N, 3)
            Gradients w.r.t. [mu, log_sigma_u, log_sigma_d].
        """
        N = preds.shape[0]
        mu = preds[:, 0]
        sigma_u = np.exp(preds[:, 1])
        sigma_d = np.exp(preds[:, 2])

        # Floor sigmas for numerical safety
        sigma_u = np.maximum(sigma_u, _EPSILON)
        sigma_d = np.maximum(sigma_d, _EPSILON)

        residual = y_point_diff - mu  # x - mu
        upper_mask = y_point_diff >= mu  # I[x >= mu]
        lower_mask = ~upper_mask         # I[x < mu]

        # --- d(NLL)/d(mu) ---
        grad_mu = np.zeros(N, dtype=np.float64)
        grad_mu[upper_mask] = -residual[upper_mask] / (sigma_u[upper_mask] ** 2)
        grad_mu[lower_mask] = -residual[lower_mask] / (sigma_d[lower_mask] ** 2)

        # --- d(NLL)/d(log_sigma_u) = I[x>=mu] * (1 - (x-mu)^2 / sigma_u^2) ---
        grad_log_sigma_u = np.zeros(N, dtype=np.float64)
        grad_log_sigma_u[upper_mask] = (
            1.0 - (residual[upper_mask] ** 2) / (sigma_u[upper_mask] ** 2)
        )

        # --- d(NLL)/d(log_sigma_d) = I[x<mu] * (1 - (x-mu)^2 / sigma_d^2) ---
        grad_log_sigma_d = np.zeros(N, dtype=np.float64)
        grad_log_sigma_d[lower_mask] = (
            1.0 - (residual[lower_mask] ** 2) / (sigma_d[lower_mask] ** 2)
        )

        # --- L1 penalty gradient on mu ---
        # d/d(mu) of lambda * |x - mu| = lambda * sign(mu - x)
        l1_grad = np.zeros(N, dtype=np.float64)
        l1_grad[y_point_diff < mu] = lambda_l1   # overestimate: push mu down
        l1_grad[y_point_diff > mu] = -lambda_l1   # underestimate: push mu up
        # y_point_diff == mu: subgradient = 0

        grad_mu += l1_grad

        return np.column_stack([grad_mu, grad_log_sigma_u, grad_log_sigma_d])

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
    # Loss evaluation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_loss_from_preds(
        preds: np.ndarray,
        y_point_diff: np.ndarray,
        lambda_l1: float,
    ) -> float:
        """Compute split-normal NLL + L1 penalty from pre-computed predictions.

        Parameters
        ----------
        preds : ndarray, shape (N, 3)
            Column 0: mu, Column 1: log_sigma_u, Column 2: log_sigma_d.
        y_point_diff : ndarray, shape (N,)
        lambda_l1 : float

        Returns
        -------
        float
        """
        mu = preds[:, 0]
        sigma_u = np.maximum(np.exp(preds[:, 1]), _EPSILON)
        sigma_d = np.maximum(np.exp(preds[:, 2]), _EPSILON)

        residual = y_point_diff - mu
        upper_mask = y_point_diff >= mu
        lower_mask = ~upper_mask

        nll = np.zeros(len(y_point_diff), dtype=np.float64)
        nll[upper_mask] = (
            np.log(sigma_u[upper_mask])
            + (residual[upper_mask] ** 2) / (2.0 * sigma_u[upper_mask] ** 2)
        )
        nll[lower_mask] = (
            np.log(sigma_d[lower_mask])
            + (residual[lower_mask] ** 2) / (2.0 * sigma_d[lower_mask] ** 2)
        )

        l1 = lambda_l1 * np.abs(residual)

        return float(np.mean(nll + l1))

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
    ) -> SplitNormalGBTEnsemble:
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
            after ``patience`` rounds without improvement in validation Brier.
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
            "Fitting split-normal GBT ensemble: n_estimators=%d, max_depth=%d, "
            "min_samples_leaf=%d, lr=%.4f, max_features=%d/%d, lambda_l1=%.3f",
            self.n_estimators, self.max_depth, self.min_samples_leaf,
            self.learning_rate, max_features, n_features, self.lambda_l1,
        )

        # Fit base estimator
        self._base_estimator = SplitNormalBaseEstimator()
        self._base_estimator.fit(X_train, y_point_diff, y_wins)
        self._learners = []
        self._train_losses = []
        self._val_losses = []

        # Initialize RNG
        rng = np.random.RandomState(self.random_state)

        # Early stopping state
        best_val_loss = float("inf")
        best_n = 0
        patience_counter = 0
        prev_train_loss = float("inf")

        for i in range(self.n_estimators):
            # --- Forward pass on ALL training rows ---
            preds = self._predict_raw(X_train)

            # --- Compute train loss (inline, avoids redundant _predict_raw) ---
            train_loss = self._compute_loss_from_preds(
                preds, y_point_diff, self.lambda_l1,
            )
            self._train_losses.append(train_loss)

            # --- Compute analytical gradients ---
            full_grads = self._compute_analytical_gradients(
                preds, y_point_diff, self.lambda_l1,
            )

            # --- Compute observation weights ---
            # When using game-level bootstrap, compute weights on canonical
            # rows only (first n_games rows) to avoid double-counting.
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
                # Game-level bootstrap: sample game indices from [0, n_games),
                # then include both canonical (i) and swapped (i + n_games).
                probs = weights / weights.sum()
                game_idx = rng.choice(n_games, size=n_games, replace=True, p=probs)
                boot_idx = np.concatenate([game_idx, game_idx + n_games])
            else:
                probs = weights / weights.sum()
                boot_idx = rng.choice(N, size=N, replace=True, p=probs)

            # --- Extract gradients at bootstrapped indices, negate ---
            neg_grads = -full_grads[boot_idx]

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

            self._learners.append(
                LearnerRecord(tree=tree, z_mean=z_mean, z_std=z_std)
            )

            # --- Validation loss (Brier score from implied win probability) ---
            val_loss = None
            if has_val:
                val_preds = self._predict_raw(X_v)
                sigma_u_val = np.maximum(np.exp(val_preds[:, 1]), _EPSILON)
                sigma_d_val = np.maximum(np.exp(val_preds[:, 2]), _EPSILON)
                win_prob = split_normal_win_prob(
                    val_preds[:, 0], sigma_u_val, sigma_d_val,
                )
                val_loss = float(np.mean((win_prob - y_val_wins) ** 2))
                self._val_losses.append(val_loss)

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
                    f" — train_loss: {train_loss:.6f}"
                )
                if val_loss is not None:
                    msg += (
                        f" | val_brier: {val_loss:.6f}"
                        f" (best: {best_val_loss:.6f} @ round {best_n})"
                    )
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
                    "Best val_brier=%.6f at round %d.",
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
            Column 3: P(team A wins) from split-normal CDF.
        """
        raw = self.predict(X)  # (N, 3)
        mu = raw[:, 0]
        sigma_u = np.maximum(np.exp(raw[:, 1]), _EPSILON)
        sigma_d = np.maximum(np.exp(raw[:, 2]), _EPSILON)

        p_win = split_normal_win_prob(mu, sigma_u, sigma_d)

        return np.column_stack([mu, raw[:, 1], raw[:, 2], p_win])
