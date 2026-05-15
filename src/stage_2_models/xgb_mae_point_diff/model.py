"""XGBoost MAE-optimised point-differential prediction model.

Trains an XGBRegressor with ``reg:absoluteerror`` objective to predict
point differential (TeamA − TeamB).  Hyperparameter tuning uses random
search scored on validation MAE with median-of-top-K selection.

Classes
-------
XGBMAEPointDiffModel
    Full pipeline: feature selection, NaN handling (XGBoost native),
    hyperparameter tuning (random search → median-of-top-5), fitting,
    and prediction.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

from src.stage_2_models.benchmark_models import _INCREASED_FEATURE_SET_COLS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PARAM_DISTRIBUTIONS: dict[str, list] = {
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}

_DEFAULT_PARAMS: dict = {
    "objective": "reg:absoluteerror",
    "eval_metric": "mae",
    "n_estimators": 2000,
    "verbosity": 0,
    "random_state": 42,
    "n_jobs": 1,  # must be 1 to avoid segfaults with OMP on WSL2
    "tree_method": "hist",
}

_EARLY_STOPPING_ROUNDS: int = 50


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class XGBMAEPointDiffModel:
    """XGBoost regressor for point differential, optimised on MAE.

    Parameters
    ----------
    feature_cols :
        Feature column names.  Defaults to ``_INCREASED_FEATURE_SET_COLS``.
    param_distributions :
        Hyperparameter search space for random search.
    n_search_iter :
        Number of random configurations to evaluate during tuning.
    random_state :
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        param_distributions: dict[str, list] | None = None,
        n_search_iter: int = 60,
        random_state: int = 42,
    ) -> None:
        self._requested_cols = feature_cols or list(_INCREASED_FEATURE_SET_COLS)
        self._param_distributions = param_distributions or _PARAM_DISTRIBUTIONS
        self._n_search_iter = n_search_iter
        self._random_state = random_state

        self._feature_cols: list[str] = []
        self._model: XGBRegressor | None = None
        self._best_params: dict = {}

    # ------------------------------------------------------------------
    # Feature helpers
    # ------------------------------------------------------------------

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """Intersect requested columns with those present in *df*."""
        self._feature_cols = [c for c in self._requested_cols if c in df.columns]
        return self._feature_cols

    def prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract feature columns as a DataFrame (XGBoost handles NaN natively)."""
        if not self._feature_cols:
            self.get_feature_cols(df)
        return df[self._feature_cols].copy()

    # ------------------------------------------------------------------
    # Tuning
    # ------------------------------------------------------------------

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> dict:
        """Random search over param distributions, scored by MAE on val.

        Trains each configuration with early stopping on *X_val*.  Takes the
        top 5 results and returns the median hyperparameters (including
        ``n_estimators`` from early stopping counts).
        """
        sampler = list(
            ParameterSampler(
                self._param_distributions,
                n_iter=self._n_search_iter,
                random_state=self._random_state,
            )
        )

        logger.info("XGB MAE tuning: %d configurations", len(sampler))

        results: list[tuple[dict, float, int]] = []
        best_so_far = float("inf")

        for i, params in enumerate(sampler):
            try:
                merged = {**_DEFAULT_PARAMS, **params}
                clf = XGBRegressor(**merged, early_stopping_rounds=_EARLY_STOPPING_ROUNDS)
                clf.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                best_n = clf.best_iteration + 1
                val_mae = float(clf.best_score)
            except Exception:
                logger.warning(
                    "Config %d/%d failed, skipping", i + 1, len(sampler),
                )
                continue

            results.append((dict(params), val_mae, best_n))
            if val_mae < best_so_far:
                best_so_far = val_mae

            if (i + 1) % 10 == 0 or i == 0:
                logger.info(
                    "  XGB MAE tuning: %d/%d done, best MAE=%.4f",
                    i + 1, len(sampler), best_so_far,
                )

        if not results:
            raise RuntimeError("All tuning configurations failed")

        # Top 5 by MAE
        top_k = min(5, len(results))
        sorted_results = sorted(results, key=lambda r: r[1])
        top_results = sorted_results[:top_k]

        logger.info(
            "XGB MAE tuning: top-%d MAE range [%.4f, %.4f]",
            top_k, top_results[0][1], top_results[-1][1],
        )
        for j, (cfg, mae_val, n_est) in enumerate(top_results, 1):
            logger.info("  #%d: MAE=%.4f n_est=%d %s", j, mae_val, n_est, cfg)

        # Median of each hyperparameter across top-K
        _INT_HP = {"max_depth", "min_child_weight", "n_estimators"}
        all_hp_names = list(top_results[0][0].keys())

        median_params: dict = {}
        for hp in all_hp_names:
            values = [r[0][hp] for r in top_results]
            med = float(np.median(values))
            median_params[hp] = int(round(med)) if hp in _INT_HP else med

        # Median n_estimators from early-stopping counts
        n_est_values = [r[2] for r in top_results]
        median_params["n_estimators"] = int(round(float(np.median(n_est_values))))

        logger.info(
            "XGB MAE median-of-top-%d params: %s (best single MAE=%.4f)",
            top_k, median_params, top_results[0][1],
        )
        self._best_params = median_params
        return median_params

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        params: dict | None = None,
    ) -> None:
        """Fit XGBRegressor with the given (or tuned) parameters."""
        p = params or self._best_params
        merged = {**_DEFAULT_PARAMS, **p}
        # Remove early_stopping_rounds for final fit (fixed n_estimators)
        merged.pop("early_stopping_rounds", None)

        self._model = XGBRegressor(**merged)
        self._model.fit(X_train, y_train, verbose=False)

        logger.info(
            "XGB MAE fitted: n_estimators=%d, max_depth=%s, lr=%s",
            merged.get("n_estimators", "?"),
            merged.get("max_depth", "?"),
            merged.get("learning_rate", "?"),
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict point differential (TeamA − TeamB)."""
        return self._model.predict(X)

    # ------------------------------------------------------------------
    # Evaluation metrics
    # ------------------------------------------------------------------

    def mae(self, X: pd.DataFrame, y: np.ndarray) -> float:
        return float(np.mean(np.abs(self.predict(X) - y)))

    def mse(self, X: pd.DataFrame, y: np.ndarray) -> float:
        return float(np.mean((self.predict(X) - y) ** 2))

    def accuracy(self, X: pd.DataFrame, y: np.ndarray) -> float:
        """Sign-agreement accuracy: fraction where sign(pred) matches sign(y).

        Games with y == 0 (exact ties) are excluded.
        """
        preds = self.predict(X)
        nonzero = y != 0
        if not np.any(nonzero):
            return 0.0
        return float(np.mean(np.sign(preds[nonzero]) == np.sign(y[nonzero])))
