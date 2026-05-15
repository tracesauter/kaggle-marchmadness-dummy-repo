"""MAE-optimised point-differential prediction model.

Composite architecture inspired by ResidualBoostedModel:
    1. Fit StandardScaler → SGDRegressor (Huber loss, δ=4.0, elastic net) on
       scaled features to predict point differential (TeamA − TeamB).
    2. Compute residuals: y_true − linear_pred.
    3. Fit RandomForestRegressor (criterion='absolute_error') on *unscaled*
       features → residuals.
    4. Predict: linear_pred + alpha × RF_pred.

Classes
-------
MAEPointDiffModel
    Full pipeline: feature selection, NaN imputation, hyperparameter tuning
    (random search scored on validation MAE, median-of-top-5), fitting, and
    prediction.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import StandardScaler

from src.stage_2_models.benchmark_models import _INCREASED_FEATURE_SET_COLS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ALPHA: float = 0.1  # blending weight for RF residual correction

_PARAM_DISTRIBUTIONS: dict[str, list] = {
    "alpha": [0.0001, 0.001, 0.01, 0.1],
    "l1_ratio": [0.0, 0.15, 0.5, 0.85, 1.0],
    "rf_max_depth": [3, 4, 6, 8, None],
    "rf_min_samples_leaf": [10, 20, 30, 50],
}

_HUBER_EPSILON: float = 4.0
_SGD_MAX_ITER: int = 10_000
_SGD_TOL: float = 1e-4
_RF_N_ESTIMATORS: int = 100


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class MAEPointDiffModel:
    """Linear (Huber) + Random Forest residual corrector for point differential.

    Parameters
    ----------
    feature_cols :
        Feature column names.  Defaults to ``_INCREASED_FEATURE_SET_COLS``.
    param_distributions :
        Hyperparameter search space.
    n_search_iter :
        Number of random configurations to evaluate during tuning.
    alpha :
        Blending weight for the RF residual correction.
    random_state :
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        param_distributions: dict[str, list] | None = None,
        n_search_iter: int = 40,
        alpha: float = _ALPHA,
        random_state: int = 42,
    ) -> None:
        self._requested_cols = feature_cols or list(_INCREASED_FEATURE_SET_COLS)
        self._param_distributions = param_distributions or _PARAM_DISTRIBUTIONS
        self._n_search_iter = n_search_iter
        self._alpha = alpha
        self._random_state = random_state

        self._feature_cols: list[str] = []
        self._medians: pd.Series | None = None
        self._scaler: StandardScaler | None = None
        self._lr_model: SGDRegressor | None = None
        self._rf_model: RandomForestRegressor | None = None
        self._best_params: dict = {}

    # ------------------------------------------------------------------
    # Feature / imputation helpers
    # ------------------------------------------------------------------

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        self._feature_cols = [c for c in self._requested_cols if c in df.columns]
        return self._feature_cols

    def fit_imputer(self, df: pd.DataFrame) -> None:
        """Compute per-column medians on training data for NaN imputation."""
        if not self._feature_cols:
            self.get_feature_cols(df)
        self._medians = df[self._feature_cols].median()

    def prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        if not self._feature_cols:
            self.get_feature_cols(df)
        out = df[self._feature_cols].copy()
        if self._medians is not None:
            out = out.fillna(self._medians)
        return out.to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------
    # Composite model internals
    # ------------------------------------------------------------------

    @staticmethod
    def _split_params(params: dict) -> tuple[dict, dict]:
        """Split combined params into linear-model and RF parameter dicts."""
        lr_params = {
            k: v for k, v in params.items() if k in ("alpha", "l1_ratio")
        }
        rf_params: dict = {}
        if "rf_max_depth" in params:
            rf_params["max_depth"] = params["rf_max_depth"]
        if "rf_min_samples_leaf" in params:
            rf_params["min_samples_leaf"] = params["rf_min_samples_leaf"]
        return lr_params, rf_params

    def _fit_composite(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        lr_params: dict,
        rf_params: dict,
    ) -> tuple[StandardScaler, SGDRegressor, RandomForestRegressor]:
        """Fit the linear + RF composite and return components."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)

        lr = SGDRegressor(
            loss="huber",
            epsilon=_HUBER_EPSILON,
            penalty="elasticnet",
            alpha=lr_params.get("alpha", 0.01),
            l1_ratio=lr_params.get("l1_ratio", 0.15),
            max_iter=_SGD_MAX_ITER,
            tol=_SGD_TOL,
            random_state=self._random_state,
        )
        lr.fit(X_scaled, y_train)

        lr_pred = lr.predict(X_scaled)
        residuals = y_train - lr_pred

        rf = RandomForestRegressor(
            n_estimators=_RF_N_ESTIMATORS,
            criterion="absolute_error",
            n_jobs=4,
            random_state=self._random_state,
            **rf_params,
        )
        rf.fit(X_train, residuals)

        return scaler, lr, rf

    def _predict_composite(
        self,
        X: np.ndarray,
        scaler: StandardScaler,
        lr: SGDRegressor,
        rf: RandomForestRegressor,
    ) -> np.ndarray:
        """Produce blended point-differential predictions."""
        X_scaled = scaler.transform(X)
        lr_pred = lr.predict(X_scaled)
        rf_correction = rf.predict(X)
        return lr_pred + self._alpha * rf_correction

    # ------------------------------------------------------------------
    # Tuning
    # ------------------------------------------------------------------

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Random search over param distributions, scored by MAE on val.

        Samples ``n_search_iter`` configurations, evaluates each on
        non-augmented validation data, takes the top 5, and returns the
        median hyperparameters.
        """
        sampler = list(
            ParameterSampler(
                self._param_distributions,
                n_iter=self._n_search_iter,
                random_state=self._random_state,
            )
        )

        logger.info("MAEPointDiff tuning: %d configurations", len(sampler))

        results: list[tuple[dict, float]] = []
        best_so_far = float("inf")

        for i, params in enumerate(sampler):
            lr_params, rf_params = self._split_params(params)
            try:
                scaler, lr, rf = self._fit_composite(
                    X_train, y_train, lr_params, rf_params,
                )
                preds = self._predict_composite(X_val, scaler, lr, rf)
                score = float(np.mean(np.abs(preds - y_val)))
            except Exception:
                logger.warning(
                    "Config %d/%d failed, skipping", i + 1, len(sampler),
                )
                continue

            results.append((params, score))
            if score < best_so_far:
                best_so_far = score

            if (i + 1) % 5 == 0 or i == 0:
                logger.info(
                    "  MAEPointDiff tuning: %d/%d done, best MAE=%.4f",
                    i + 1, len(sampler), best_so_far,
                )

        if not results:
            raise RuntimeError("All tuning configurations failed")

        # Top 5 by MAE
        top_k = min(5, len(results))
        sorted_results = sorted(results, key=lambda r: r[1])
        top_results = sorted_results[:top_k]

        logger.info(
            "MAEPointDiff tuning: top-%d MAE range [%.4f, %.4f]",
            top_k, top_results[0][1], top_results[-1][1],
        )

        # Median of each hyperparameter across top-K
        _NONE_SENTINEL = 50
        _INT_HP = {"rf_max_depth", "rf_min_samples_leaf"}
        all_hp_names = list(top_results[0][0].keys())

        median_params: dict = {}
        for hp in all_hp_names:
            values = [
                _NONE_SENTINEL if r[0][hp] is None else r[0][hp]
                for r in top_results
            ]
            med = float(np.median(values))
            if hp in _INT_HP:
                rounded = int(round(med))
                if hp == "rf_max_depth" and rounded >= _NONE_SENTINEL:
                    median_params[hp] = None
                else:
                    median_params[hp] = rounded
            else:
                median_params[hp] = med

        logger.info(
            "MAEPointDiff median-of-top-%d params: %s (best single MAE=%.4f)",
            top_k, median_params, top_results[0][1],
        )
        self._best_params = median_params
        return median_params

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        lr_params, rf_params = self._split_params(p)

        self._scaler, self._lr_model, self._rf_model = self._fit_composite(
            X_train, y_train, lr_params, rf_params,
        )
        logger.info(
            "MAEPointDiff fitted: LR(%s) + RF(%s), alpha=%.2f",
            lr_params, rf_params, self._alpha,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict point differential (TeamA − TeamB)."""
        return self._predict_composite(
            X, self._scaler, self._lr_model, self._rf_model,
        )

    # ------------------------------------------------------------------
    # Evaluation metrics
    # ------------------------------------------------------------------

    def mae(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(np.abs(self.predict(X) - y)))

    def mse(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.predict(X) - y) ** 2))

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """Sign-agreement accuracy: fraction where sign(pred) matches sign(y).

        Games with y == 0 (exact ties) are excluded from the calculation.
        """
        preds = self.predict(X)
        nonzero = y != 0
        if not np.any(nonzero):
            return 0.0
        return float(np.mean(np.sign(preds[nonzero]) == np.sign(y[nonzero])))
