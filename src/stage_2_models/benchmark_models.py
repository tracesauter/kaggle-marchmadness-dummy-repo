"""Benchmark Stage 2 models: Random Forest, LightGBM, and Logistic Regression.

Provides benchmark models for predicting P(TeamA beats TeamB) in NCAA
tournament games, along with data splitting utilities and an analytics
generator for feature importance, calibration, and diagnostic plots.

Usage:
    from src.stage_2_models.benchmark_models import (
        DataSplitter,
        RandomForestBenchmark,
        LightGBMBenchmark,
        LogisticRegressionBenchmark,
        AnalyticsGenerator,
    )
"""

from __future__ import annotations

import logging
import multiprocessing
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_METADATA_COLS: list[str] = ["Season", "DayNum", "TeamA", "TeamB", "target_a_wins"]

_INCREASED_FEATURE_SET_COLS: list[str] = [
    "ctx_gender",
    # CF (3)
    # "cf_prob_a_wins",
    # "cf_prob_b_wins",
    "cf_logit_diff",
    # NCF (3)
    # "ncf_prob_a_wins",
    # "ncf_prob_b_wins",
    "ncf_logit_diff",
    # ELO (12)
    "elo_diff_k15",
    "elo_diff_k25",
    "elo_diff_k35",
    "elo_win_prob_k15",
    "elo_win_prob_k25",
    "elo_win_prob_k35",
    # Seeds (5)
    "seed_diff",
    # Season summary (21)
    # "A_ss_win_rate",
    # "B_ss_win_rate",
    # "A_ss_pts_per_game",
    # "B_ss_pts_per_game",
    # "A_ss_opp_pts_per_game",
    # "B_ss_opp_pts_per_game",
    "A_ss_margin_avg",
    "B_ss_margin_avg",
    "A_ss_score_std",
    "B_ss_score_std",
    # "A_ss_pythagorean_wp",
    # "B_ss_pythagorean_wp",
    # "A_ss_sos_win_rate",
    # "B_ss_sos_win_rate",
    "diff_ss_win_rate",
    # "diff_ss_pts_per_game",
    "diff_ss_margin_avg",
    "diff_ss_pythagorean_wp",
    "diff_ss_sos_win_rate",
    # Close game / conf features (always available, ~0-4% NaN)
    # "A_conf_close_game_win_rate",
    # "B_conf_close_game_win_rate",
    # "A_conf_close_game_count",
    # "B_conf_close_game_count",
    "diff_conf_close_game_win_rate",
    # "A_conf_reg_season_margin_avg",
    # "B_conf_reg_season_margin_avg",
    "diff_conf_reg_season_margin_avg",
    # model based features (0-100% NaN depending on model)
    "tree_pred_point_diff",
    # "tree_pred_point_diff_abs",
    # "tree_pred_point_diff_reverse",
    # "diff_tree_team_net_rating",
    # "A_tree_team_possessions_per_game",
    # "B_tree_team_possessions_per_game",
    "diff_pom_rank",
    "ncf_pd_predicted_diff",
    "ncf_pd_predicted_diff_reverse"
]

_RF_FEATURE_COLS: list[str] = [
    "ctx_gender",
    # CF (3)
    "cf_prob_a_wins",
    "cf_prob_b_wins",
    "cf_logit_diff",
    # NCF (3)
    "ncf_prob_a_wins",
    "ncf_prob_b_wins",
    "ncf_logit_diff",
    # ELO (12)
    "A_elo_k15",
    "A_elo_k25",
    "A_elo_k35",
    "B_elo_k15",
    "B_elo_k25",
    "B_elo_k35",
    "elo_diff_k15",
    "elo_diff_k25",
    "elo_diff_k35",
    "elo_win_prob_k15",
    "elo_win_prob_k25",
    "elo_win_prob_k35",
    # Seeds (5)
    "A_seed",
    "B_seed",
    "seed_diff",
    "seed_sum",
    "same_region",
    # Season summary (21)
    "A_ss_win_rate",
    "B_ss_win_rate",
    "A_ss_pts_per_game",
    "B_ss_pts_per_game",
    "A_ss_opp_pts_per_game",
    "B_ss_opp_pts_per_game",
    "A_ss_margin_avg",
    "B_ss_margin_avg",
    "A_ss_score_std",
    "B_ss_score_std",
    "A_ss_games_played",
    "B_ss_games_played",
    "A_ss_pythagorean_wp",
    "B_ss_pythagorean_wp",
    "A_ss_sos_win_rate",
    "B_ss_sos_win_rate",
    "diff_ss_win_rate",
    "diff_ss_pts_per_game",
    "diff_ss_margin_avg",
    "diff_ss_pythagorean_wp",
    "diff_ss_sos_win_rate",
    # Close game / conf features (always available, ~0-4% NaN)
    "A_conf_close_game_win_rate",
    "B_conf_close_game_win_rate",
    "A_conf_close_game_count",
    "B_conf_close_game_count",
    "diff_conf_close_game_win_rate",
    "A_conf_reg_season_margin_avg",
    "B_conf_reg_season_margin_avg",
    "diff_conf_reg_season_margin_avg",
    # Conf standing (0% NaN)
    "A_conf_conf_standing_rank",
    "B_conf_conf_standing_rank",
    "diff_conf_conf_standing_rank",
    # Indicator
    "has_conf_tourney_features",
]

_RF_NAN_FILL: dict[str, float] = {
    "A_conf_close_game_win_rate": 0.5,
    "B_conf_close_game_win_rate": 0.5,
    "diff_conf_close_game_win_rate": 0.0,
}

_RF_PARAM_GRID: dict[str, list] = {
    "n_estimators": [200, 400],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [5, 10, 20, 30],
}

_LGBM_PARAM_GRID: dict[str, list] = {
    "max_depth": [4, 6, 8],
    "min_child_samples": [10, 20, 30],
    "num_leaves": [15, 31, 63],
    "learning_rate": [0.05, 0.1],
}

_LGBM_DEFAULT_PARAMS: dict = {
    "objective": "binary",
    "metric": "binary_logloss",
    "n_estimators": 2000,
    "verbosity": -1,
    "random_state": 42,
    "n_jobs": 4,
}

_XGB_PARAM_DISTRIBUTIONS: dict[str, list] = {
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}

_XGB_DEFAULT_PARAMS: dict = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 2000,
    "verbosity": 0,
    "random_state": 42,
    "n_jobs": 1,  # must be 1 to avoid segfaults with OMP_NUM_THREADS>1 on WSL2/old glibc
    "tree_method": "hist",
}

_XGB_N_SEARCH_ITER: int = 60

_REDUCED_RF_FEATURE_COLS: list[str] = [
    # Seeds (3)
    "A_seed",
    "B_seed",
    "seed_diff",
    # ELO (12)
    "A_elo_k15",
    "A_elo_k25",
    "A_elo_k35",
    "B_elo_k15",
    "B_elo_k25",
    "B_elo_k35",
    "elo_diff_k15",
    "elo_diff_k25",
    "elo_diff_k35",
    "elo_win_prob_k15",
    "elo_win_prob_k25",
    "elo_win_prob_k35",
    # NCF (3)
    "ncf_prob_a_wins",
    "ncf_prob_b_wins",
    "ncf_logit_diff",
]

_REDUCED_LR_FEATURE_COLS: list[str] = [
    # Seeds (2 — no seed_diff to avoid collinearity)
    "A_seed",
    "B_seed",
    # ELO (9 — no elo_diff_k* to avoid collinearity with A/B elo)
    "A_elo_k15",
    "A_elo_k25",
    "A_elo_k35",
    "B_elo_k15",
    "B_elo_k25",
    "B_elo_k35",
    "elo_win_prob_k15",
    "elo_win_prob_k25",
    "elo_win_prob_k35",
    # NCF (3)
    "ncf_prob_a_wins",
    "ncf_prob_b_wins",
    "ncf_logit_diff",
]

_REDUCED_RF_PARAM_GRID: dict[str, list] = {
    "n_estimators": [200, 400],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [5, 10, 20, 30],
}

_REDUCED_LR_PARAM_GRID: dict[str, list] = {
    "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
}

_SIMPLEST_RF_FEATURE_COLS: list[str] = [
    # Seeds (3)
    "A_seed",
    "B_seed",
    "seed_diff",
    # Season summary — points per game (2)
    "A_ss_pts_per_game",
    "B_ss_pts_per_game",
    # Season summary — win rate (2)
    "A_ss_win_rate",
    "B_ss_win_rate",
]

_SIMPLEST_LR_FEATURE_COLS: list[str] = [
    # Seeds (2 — no seed_diff to avoid collinearity)
    "A_seed",
    "B_seed",
    # Season summary — points per game (2)
    "A_ss_pts_per_game",
    "B_ss_pts_per_game",
    # Season summary — win rate (2)
    "A_ss_win_rate",
    "B_ss_win_rate",
]

_SIMPLEST_RF_PARAM_GRID: dict[str, list] = {
    "n_estimators": [200, 400],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [5, 10, 20, 30],
}

_SIMPLEST_LR_PARAM_GRID: dict[str, list] = {
    "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
}

_LOGREG_RF_PARAM_GRID: dict[str, list] = {
    "C": [1.0, 5.0, 10.0],
    "l1_ratio": [0.1, 0.3, 0.5],
}

_LOGREG_FULL_PARAM_GRID: dict[str, list] = {
    "C": [0.01, 0.05, 0.1, 0.5],
    "l1_ratio": [0.3, 0.5, 0.7, 0.9],
}

_RESIDUAL_BOOSTED_PARAM_DISTRIBUTIONS: dict[str, list] = {
    "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    "l1_ratio": [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    "rf_max_depth": [3, 4, 6, 8, None],
    "rf_min_samples_leaf": [10, 20, 30, 50],
}

_RESIDUAL_BOOSTED_ALPHA: float = 0.1


# ---------------------------------------------------------------------------
# Collinearity filter for logistic regression
# ---------------------------------------------------------------------------


def _filter_collinear_for_lr(cols: list[str]) -> list[str]:
    """Remove features that are perfect linear combinations of others.

    Only applied to logistic regression models. Tree-based models are
    unaffected by collinearity and keep all features.
    """
    col_set = set(cols)
    to_remove: set[str] = set()

    # seed_diff = A_seed - B_seed, seed_sum = A_seed + B_seed
    if "A_seed" in col_set and "B_seed" in col_set:
        to_remove.update({"seed_diff", "seed_sum"})

    # elo_diff_k* = A_elo_k* - B_elo_k*
    for k in [15, 25, 35]:
        if f"A_elo_k{k}" in col_set and f"B_elo_k{k}" in col_set:
            to_remove.add(f"elo_diff_k{k}")

    # diff_* columns are A_* - B_* (check that both constituents exist)
    for col in list(col_set):
        if not col.startswith("diff_"):
            continue
        suffix = col[len("diff_"):]
        # Try common prefixes for the constituent columns
        for a_prefix, b_prefix in [("A_", "B_"), ("A_ss_", "B_ss_"),
                                    ("A_conf_", "B_conf_"),
                                    ("A_tree_", "B_tree_"),
                                    ("A_massey_", "B_massey_")]:
            a_candidate = f"{a_prefix}{suffix}"
            b_candidate = f"{b_prefix}{suffix}"
            if a_candidate in col_set and b_candidate in col_set:
                to_remove.add(col)
                break
        # Also check diff_ss_*, diff_conf_*, diff_tree_*, diff_massey_*
        for group_prefix in ["ss_", "conf_", "tree_", "massey_"]:
            if suffix.startswith(group_prefix):
                inner = suffix[len(group_prefix):]
                a_candidate = f"A_{group_prefix}{inner}"
                b_candidate = f"B_{group_prefix}{inner}"
                if a_candidate in col_set and b_candidate in col_set:
                    to_remove.add(col)
                    break

    # Reverse predictions are near-perfect linear combos of forward predictions
    to_remove.update({"tree_pred_point_diff_reverse", "tree_pred_point_total_reverse"})

    # matchup_off_vs_def_a/b are linear combos of tree off/def ratings
    to_remove.update({"matchup_off_vs_def_a", "matchup_off_vs_def_b"})

    filtered = [c for c in cols if c not in to_remove]

    n_removed = len(cols) - len(filtered)
    if n_removed > 0:
        logger.info(
            "LR collinearity filter: removed %d features (%d → %d)",
            n_removed, len(cols), len(filtered),
        )

    return filtered


# ---------------------------------------------------------------------------
# DataSplitter
# ---------------------------------------------------------------------------


class DataSplitter:
    """Splits the Stage 2 dataset into train/val/test partitions.

    Splitting follows the temporal strategy from stage2_strategy.txt:
        Train:      M 1985-2017, W 1998-2017
        Validation: M & W 2018, 2019
        Test:       M & W 2021, 2022
        Holdout:    2023, 2024, 2025 (never returned)
    """

    TRAIN_SEASONS_END: int = 2017
    VAL_SEASONS: list[int] = [2018, 2019]
    TEST_SEASONS: list[int] = [2021, 2022]
    HOLDOUT_SEASONS: list[int] = [2023, 2024, 2025]

    def split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return (train, val, test). Holdout is excluded."""
        holdout_mask = df["Season"].isin(self.HOLDOUT_SEASONS)
        val_mask = df["Season"].isin(self.VAL_SEASONS)
        test_mask = df["Season"].isin(self.TEST_SEASONS)
        train_mask = (
            (df["Season"] <= self.TRAIN_SEASONS_END) & ~holdout_mask & ~val_mask
        )

        train = df[train_mask].copy().reset_index(drop=True)
        val = df[val_mask].copy().reset_index(drop=True)
        test = df[test_mask].copy().reset_index(drop=True)

        logger.info(
            "Data split — Train: %d rows (%d seasons) | Val: %d rows | Test: %d rows",
            len(train),
            train["Season"].nunique(),
            len(val),
            len(test),
        )
        return train, val, test

    def phase1_subset(
        self,
        train: pd.DataFrame,
        train_frac: float = 0.30,
        val_frac: float = 0.20,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Sample seasons from train for Phase 1 initial analysis.

        Samples at the SEASON level to avoid mixing seasons across boundaries.

        Returns (phase1_train, phase1_val).
        """
        rng = np.random.default_rng(random_state)
        seasons = np.array(sorted(train["Season"].unique()))
        rng.shuffle(seasons)

        n_train = max(1, int(len(seasons) * train_frac))
        n_val = max(1, int(len(seasons) * val_frac))

        p1_train_seasons = set(seasons[:n_train].tolist())
        p1_val_seasons = set(seasons[n_train : n_train + n_val].tolist())

        p1_train = (
            train[train["Season"].isin(p1_train_seasons)].copy().reset_index(drop=True)
        )
        p1_val = (
            train[train["Season"].isin(p1_val_seasons)].copy().reset_index(drop=True)
        )

        logger.info(
            "Phase 1 subset — Train: %d rows (%d seasons: %s) | "
            "Val: %d rows (%d seasons: %s)",
            len(p1_train),
            len(p1_train_seasons),
            sorted(p1_train_seasons),
            len(p1_val),
            len(p1_val_seasons),
            sorted(p1_val_seasons),
        )
        return p1_train, p1_val


# ---------------------------------------------------------------------------
# Base model class
# ---------------------------------------------------------------------------


class _BenchmarkModelBase(ABC):
    """Abstract base for Stage 2 benchmark models."""

    def __init__(self, random_state: int = 42) -> None:
        self._random_state = random_state
        self._model: object = None
        self._feature_cols: list[str] = []
        self._best_params: dict = {}

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """Return the list of feature column names used by this model."""

    @abstractmethod
    def prepare_X(self, df: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Prepare feature matrix from a DataFrame."""

    @abstractmethod
    def tune(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray,
        X_val: np.ndarray | pd.DataFrame,
        y_val: np.ndarray,
    ) -> dict:
        """Tune hyperparameters and return best params."""

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        """Train the model."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return P(target_a_wins=1) for each row."""

    def brier_score(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray
    ) -> float:
        """Brier score = MSE of predicted probabilities vs binary target."""
        probs = self.predict_proba(X)
        return float(np.mean((probs - y) ** 2))

    def log_loss(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray
    ) -> float:
        """Binary cross-entropy loss."""
        probs = np.clip(self.predict_proba(X), 1e-15, 1.0 - 1e-15)
        return -float(np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs)))

    def accuracy_rate(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray
    ) -> float:
        """Fraction where the predicted winner (prob > 0.5) matches actual."""
        preds = (self.predict_proba(X) > 0.5).astype(int)
        return float(np.mean(preds == y))


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------


class RandomForestBenchmark(_BenchmarkModelBase):
    """Random Forest on a configurable feature subset.

    Parameters
    ----------
    feature_cols:
        Explicit list of feature column names. Defaults to ``_RF_FEATURE_COLS``.
    nan_fill:
        Column → fill-value map for NaN imputation. Defaults to ``_RF_NAN_FILL``.
    param_grid:
        Hyperparameter search space. Defaults to ``_RF_PARAM_GRID``.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        nan_fill: dict[str, float] | None = None,
        param_grid: dict[str, list] | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self._requested_cols = feature_cols or _RF_FEATURE_COLS
        self._nan_fill = nan_fill if nan_fill is not None else _RF_NAN_FILL
        self._param_grid = param_grid or _RF_PARAM_GRID

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in self._requested_cols if c in df.columns]
        self._feature_cols = cols
        return cols

    def prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        if not self._feature_cols:
            self.get_feature_cols(df)
        out = df[self._feature_cols].copy()
        for col, fill_val in self._nan_fill.items():
            if col in out.columns:
                out[col] = out[col].fillna(fill_val)
        return out.to_numpy(dtype=np.float64)

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Grid search over param_grid, scored by Brier on validation."""
        grid = list(ParameterGrid(self._param_grid))
        best_score = float("inf")
        best_params: dict = {}

        logger.info("RF tuning: %d configurations", len(grid))
        for i, params in enumerate(grid):
            clf = RandomForestClassifier(
                random_state=self._random_state,
                n_jobs=-1,
                **params,
            )
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_val)[:, 1]
            score = float(np.mean((probs - y_val) ** 2))

            if score < best_score:
                best_score = score
                best_params = params.copy()

            if (i + 1) % 8 == 0:
                logger.info(
                    "  RF tuning: %d/%d done, best Brier=%.4f",
                    i + 1,
                    len(grid),
                    best_score,
                )

        logger.info("RF best params: %s (Brier=%.4f)", best_params, best_score)
        self._best_params = best_params
        return best_params

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        self._model = RandomForestClassifier(
            random_state=self._random_state,
            n_jobs=-1,
            **p,
        )
        self._model.fit(X_train, y_train)
        logger.info("RF fitted: %s", p)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------


class LightGBMBenchmark(_BenchmarkModelBase):
    """LightGBM on all feature columns. Handles NaN natively."""

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in df.columns if c not in _METADATA_COLS]
        self._feature_cols = cols
        return cols

    def prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._feature_cols:
            self.get_feature_cols(df)
        return df[self._feature_cols].copy()

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> dict:
        """Grid search with early stopping per configuration."""
        grid = list(ParameterGrid(_LGBM_PARAM_GRID))
        best_score = float("inf")
        best_params: dict = {}
        best_n_estimators: int = 100

        logger.info("LGBM tuning: %d configurations", len(grid))
        for i, params in enumerate(grid):
            merged = {**_LGBM_DEFAULT_PARAMS, **params}
            clf = lgb.LGBMClassifier(**merged)
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=-1),
                ],
            )
            probs = clf.predict_proba(X_val)[:, 1]
            score = float(np.mean((probs - y_val) ** 2))

            if score < best_score:
                best_score = score
                best_params = params.copy()
                best_n_estimators = clf.best_iteration_ or merged["n_estimators"]

            if (i + 1) % 9 == 0:
                logger.info(
                    "  LGBM tuning: %d/%d done, best Brier=%.4f",
                    i + 1,
                    len(grid),
                    best_score,
                )

        best_params["n_estimators"] = best_n_estimators
        logger.info("LGBM best params: %s (Brier=%.4f)", best_params, best_score)
        self._best_params = best_params
        return best_params

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        merged = {**_LGBM_DEFAULT_PARAMS, **p}

        self._model = lgb.LGBMClassifier(**merged)

        fit_kwargs: dict = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=-1),
            ]

        self._model.fit(X_train, y_train, **fit_kwargs)
        actual_iters = getattr(self._model, "best_iteration_", merged["n_estimators"])
        logger.info("LGBM fitted: %s (iters=%d)", p, actual_iters)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# XGBoost — parallel tuning worker
# ---------------------------------------------------------------------------


def _eval_xgb_config(
    params: dict,
    default_params: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict, float, int]:
    """Train a single XGBoost config and return (params, brier, best_n_estimators).

    This is a module-level function so it can be pickled by the ``spawn``
    multiprocessing context.  Each worker sets ``n_jobs=1`` to avoid thread
    oversubscription when multiple workers run concurrently.
    """
    merged = {**default_params, **params, "n_jobs": 1}
    clf = xgb.XGBClassifier(**merged, early_stopping_rounds=50)
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    probs = clf.predict_proba(X_val)[:, 1]
    score = float(np.mean((probs - y_val) ** 2))
    best_n = clf.best_iteration + 1  # 0-indexed → count
    return params, score, best_n


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


class XGBoostBenchmark(_BenchmarkModelBase):
    """XGBoost on a configurable feature subset. Handles NaN natively.

    Parameters
    ----------
    feature_cols:
        Explicit list of feature column names. Defaults to
        ``_INCREASED_FEATURE_SET_COLS``.
    param_distributions:
        Hyperparameter search space for random search. Defaults to
        ``_XGB_PARAM_DISTRIBUTIONS``.
    n_search_iter:
        Number of random configurations to evaluate. Defaults to
        ``_XGB_N_SEARCH_ITER``.
    n_tune_workers:
        Number of parallel worker processes for hyperparameter tuning.
        Each worker trains one configuration at a time with ``n_jobs=1``
        (single-threaded XGBoost) to avoid thread oversubscription.
        Set to 1 for sequential tuning. Defaults to 4.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        param_distributions: dict[str, list] | None = None,
        n_search_iter: int = _XGB_N_SEARCH_ITER,
        n_tune_workers: int = 4,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self._requested_cols = feature_cols or _INCREASED_FEATURE_SET_COLS
        self._param_distributions = param_distributions or _XGB_PARAM_DISTRIBUTIONS
        self._n_search_iter = n_search_iter
        self._n_tune_workers = n_tune_workers

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in self._requested_cols if c in df.columns]
        self._feature_cols = cols
        return cols

    def prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._feature_cols:
            self.get_feature_cols(df)
        return df[self._feature_cols].copy()

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> dict:
        """Random search with early stopping, optionally parallelised.

        When ``n_tune_workers > 1``, configurations are evaluated in parallel
        using the ``spawn`` multiprocessing context (safe with XGBoost's
        internal threading).  Each worker uses ``n_jobs=1`` to avoid
        oversubscription; the parallelism comes from running multiple
        single-threaded XGBoost fits concurrently.
        """
        sampler = list(ParameterSampler(
            self._param_distributions,
            n_iter=self._n_search_iter,
            random_state=self._random_state,
        ))

        n_workers = self._n_tune_workers
        logger.info(
            "XGB tuning: %d configurations, %d parallel worker(s)",
            len(sampler),
            n_workers,
        )

        if n_workers > 1:
            results = self._tune_in_subprocess(
                sampler, X_train, y_train, X_val, y_val, n_workers
            )
        else:
            results = self._tune_sequential(
                sampler, X_train, y_train, X_val, y_val
            )

        # Sort by Brier score (ascending) and take the top-K configs.
        top_k = min(10, len(results))
        sorted_results = sorted(results, key=lambda r: r[1])
        top_results = sorted_results[:top_k]

        best_score = top_results[0][1]
        worst_top_score = top_results[-1][1]
        logger.info(
            "XGB tuning: top-%d Brier range [%.4f, %.4f]",
            top_k, best_score, worst_top_score,
        )

        # Compute median of each hyperparameter across top-K configs.
        _INT_HP = {"max_depth", "min_child_weight", "n_estimators"}
        all_hp_names = list(top_results[0][0].keys())

        median_params: dict = {}
        for hp in all_hp_names:
            values = [r[0][hp] for r in top_results]
            med = float(np.median(values))
            median_params[hp] = int(round(med)) if hp in _INT_HP else med

        # Median n_estimators from early-stopping counts.
        n_est_values = [r[2] for r in top_results]
        median_params["n_estimators"] = int(round(float(np.median(n_est_values))))

        logger.info(
            "XGB median-of-top-%d params: %s (best single Brier=%.4f)",
            top_k, median_params, best_score,
        )
        self._best_params = median_params
        return median_params

    # -- internal helpers --------------------------------------------------

    def _tune_sequential(
        self,
        sampler: list[dict],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> list[tuple[dict, float, int]]:
        """Evaluate configs one at a time (single-process fallback)."""
        results: list[tuple[dict, float, int]] = []
        best_so_far = float("inf")
        for i, params in enumerate(sampler):
            result = _eval_xgb_config(
                params, _XGB_DEFAULT_PARAMS, X_train, y_train, X_val, y_val
            )
            results.append(result)
            if result[1] < best_so_far:
                best_so_far = result[1]
            if (i + 1) % 10 == 0:
                logger.info(
                    "  XGB tuning: %d/%d done, best Brier=%.4f",
                    i + 1, len(sampler), best_so_far,
                )
        return results

    def _tune_in_subprocess(
        self,
        sampler: list[dict],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        n_workers: int,
    ) -> list[tuple[dict, float, int]]:
        """Run all tuning in an isolated subprocess.

        Training 100+ XGBoost models leaks C-level resources on old glibc
        (WSL2), causing segfaults in the main process afterwards.  By
        running the entire tuning loop — whether sequential or parallel —
        in a child process, the main process stays clean.
        """
        import pickle
        import subprocess
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f_in:
            pickle.dump(
                (sampler, _XGB_DEFAULT_PARAMS, X_train, y_train, X_val, y_val, n_workers),
                f_in,
            )
            in_path = f_in.name

        out_path = in_path.replace(".pkl", "_out.pkl")

        project_root = str(Path(__file__).resolve().parent.parent)
        worker_code = f"""
import pickle, multiprocessing, sys, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("xgb_tune_worker")
sys.path.insert(0, {project_root!r})

import numpy as np
from src.stage_2_models.benchmark_models import _eval_xgb_config

with open({in_path!r}, "rb") as f:
    sampler, defaults, X_train, y_train, X_val, y_val, n_workers = pickle.load(f)

args_list = [
    (p, defaults, X_train, y_train, X_val, y_val)
    for p in sampler
]

if n_workers > 1:
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.starmap(_eval_xgb_config, args_list)
else:
    results = [_eval_xgb_config(*a) for a in args_list]

best = min(r[1] for r in results)
logger.info("Subprocess tuning done: %d configs, best Brier=%.4f", len(results), best)

with open({out_path!r}, "wb") as f:
    pickle.dump(results, f)
"""
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            logger.error(
                "Tuning subprocess failed (exit %d):\n%s",
                proc.returncode, proc.stderr,
            )
            raise RuntimeError("Tuning subprocess failed")

        # Log any subprocess output (progress messages)
        if proc.stderr.strip():
            for line in proc.stderr.strip().splitlines():
                logger.info("  [subprocess] %s", line.rstrip())

        with open(out_path, "rb") as f:
            results: list[tuple[dict, float, int]] = pickle.load(f)

        Path(in_path).unlink(missing_ok=True)
        Path(out_path).unlink(missing_ok=True)

        best_so_far = min(r[1] for r in results)
        logger.info(
            "  XGB tuning: %d/%d done, best Brier=%.4f",
            len(results), len(sampler), best_so_far,
        )
        return results

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        merged = {**_XGB_DEFAULT_PARAMS, **p}

        # Remove early_stopping_rounds from merged if present — only add
        # when validation data is provided.
        merged.pop("early_stopping_rounds", None)

        fit_kwargs: dict = {"verbose": False}
        if X_val is not None and y_val is not None:
            merged["early_stopping_rounds"] = 50
            fit_kwargs["eval_set"] = [(X_val, y_val)]

        self._model = xgb.XGBClassifier(**merged)
        self._model.fit(X_train, y_train, **fit_kwargs)
        actual_iters = getattr(
            self._model, "best_iteration", merged.get("n_estimators", 0)
        )
        logger.info("XGB fitted: %s (iters=%d)", p, actual_iters)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------


class LogisticRegressionBenchmark(_BenchmarkModelBase):
    """Logistic Regression with elastic-net regularization.

    Parameterized by feature set and regularization strength so the same
    class serves both the RF-feature (light regularization) and full-feature
    (stronger regularization) variants.

    Parameters
    ----------
    feature_cols:
        Explicit list of feature column names, or ``"all"`` to use every
        non-metadata column.
    nan_strategy:
        ``"fill_map"`` uses ``_RF_NAN_FILL`` (for RF-feature variant).
        ``"median"`` computes per-column medians on training data.
    param_grid:
        Search space for ``C`` and ``l1_ratio``.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | str = "all",
        nan_strategy: str = "median",
        param_grid: dict[str, list] | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self._requested_cols = feature_cols
        self._nan_strategy = nan_strategy
        self._param_grid = param_grid or _LOGREG_FULL_PARAM_GRID
        self._medians: pd.Series | None = None
        self._scaler: StandardScaler | None = None

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        if self._requested_cols == "all":
            cols = [c for c in df.columns if c not in _METADATA_COLS]
        else:
            cols = [c for c in self._requested_cols if c in df.columns]
        cols = _filter_collinear_for_lr(cols)
        self._feature_cols = cols
        return cols

    def fit_imputer(self, df: pd.DataFrame) -> None:
        """Fit the NaN imputation strategy on training data."""
        if not self._feature_cols:
            self.get_feature_cols(df)
        if self._nan_strategy == "median":
            self._medians = df[self._feature_cols].median()

    def prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        if not self._feature_cols:
            self.get_feature_cols(df)
        out = df[self._feature_cols].copy()

        if self._nan_strategy == "fill_map":
            for col, fill_val in _RF_NAN_FILL.items():
                if col in out.columns:
                    out[col] = out[col].fillna(fill_val)
        elif self._nan_strategy == "median" and self._medians is not None:
            out = out.fillna(self._medians)

        return out.to_numpy(dtype=np.float64)

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Grid search over C and l1_ratio, scored by Brier on validation."""
        grid = list(ParameterGrid(self._param_grid))
        best_score = float("inf")
        best_params: dict = {}

        logger.info("LogReg tuning: %d configurations", len(grid))
        for i, params in enumerate(grid):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=5000,
                    random_state=self._random_state,
                    **params,
                )),
            ])
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_val)[:, 1]
            score = float(np.mean((probs - y_val) ** 2))

            if score < best_score:
                best_score = score
                best_params = params.copy()

        logger.info("LogReg best params: %s (Brier=%.4f)", best_params, best_score)
        self._best_params = best_params
        return best_params

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        self._model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                max_iter=5000,
                random_state=self._random_state,
                **p,
            )),
        ])
        self._model.fit(X_train, y_train)
        logger.info("LogReg fitted: %s", p)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Residual Boosted Model (LR + RF)
# ---------------------------------------------------------------------------


class ResidualBoostedModel(_BenchmarkModelBase):
    """Logistic Regression base predictor with Random Forest residual correction.

    Pipeline:
        1. Fit StandardScaler → LogisticRegression (elastic net) on scaled features.
        2. Compute residuals: y - LR predicted probabilities.
        3. Fit RandomForestRegressor on unscaled features → residuals.
        4. Predict: LR_pred + alpha * RF_pred, clipped to [0.001, 0.999].

    Parameters
    ----------
    feature_cols:
        Feature column names. Defaults to ``_INCREASED_FEATURE_SET_COLS``.
    param_distributions:
        Hyperparameter search space. Defaults to
        ``_RESIDUAL_BOOSTED_PARAM_DISTRIBUTIONS``.
    n_search_iter:
        Number of random configurations to evaluate. Defaults to 40.
    alpha:
        Blending weight for the RF residual correction. Defaults to 0.1.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        param_distributions: dict[str, list] | None = None,
        n_search_iter: int = 40,
        alpha: float = _RESIDUAL_BOOSTED_ALPHA,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self._requested_cols = feature_cols or _INCREASED_FEATURE_SET_COLS
        self._param_distributions = (
            param_distributions or _RESIDUAL_BOOSTED_PARAM_DISTRIBUTIONS
        )
        self._n_search_iter = n_search_iter
        self._alpha = alpha
        self._scaler: StandardScaler | None = None
        self._lr_model: LogisticRegression | None = None
        self._rf_model: RandomForestRegressor | None = None
        self._medians: pd.Series | None = None

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in self._requested_cols if c in df.columns]
        self._feature_cols = cols
        return cols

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

    @staticmethod
    def _split_params(params: dict) -> tuple[dict, dict]:
        """Split combined params into LR and RF parameter dicts."""
        lr_params = {
            k: v for k, v in params.items() if k in ("C", "l1_ratio")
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
    ) -> tuple[StandardScaler, LogisticRegression, RandomForestRegressor]:
        """Fit the LR + RF composite on training data and return components."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)

        lr = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            max_iter=5000,
            random_state=self._random_state,
            **lr_params,
        )
        lr.fit(X_scaled, y_train)

        lr_probs = lr.predict_proba(X_scaled)[:, 1]
        residuals = y_train - lr_probs

        rf = RandomForestRegressor(
            n_estimators=200,
            n_jobs=-1,
            random_state=self._random_state,
            **rf_params,
        )
        rf.fit(X_train, residuals)

        return scaler, lr, rf

    def _predict_composite(
        self,
        X: np.ndarray,
        scaler: StandardScaler,
        lr: LogisticRegression,
        rf: RandomForestRegressor,
    ) -> np.ndarray:
        """Produce blended predictions from the composite model."""
        X_scaled = scaler.transform(X)
        lr_probs = lr.predict_proba(X_scaled)[:, 1]
        rf_correction = rf.predict(X)
        return np.clip(lr_probs + self._alpha * rf_correction, 0.001, 0.999)

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Random search over param distributions, scored by Brier on val.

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

        logger.info(
            "ResidualBoosted tuning: %d configurations", len(sampler)
        )

        results: list[tuple[dict, float]] = []
        best_so_far = float("inf")

        for i, params in enumerate(sampler):
            lr_params, rf_params = self._split_params(params)
            try:
                scaler, lr, rf = self._fit_composite(
                    X_train, y_train, lr_params, rf_params
                )
                probs = self._predict_composite(X_val, scaler, lr, rf)
                score = float(np.mean((probs - y_val) ** 2))
            except Exception:
                logger.warning(
                    "Config %d/%d failed (C=%.4f, l1_ratio=%.2f), skipping",
                    i + 1,
                    len(sampler),
                    params.get("C", -1),
                    params.get("l1_ratio", -1),
                )
                continue

            results.append((params, score))
            if score < best_so_far:
                best_so_far = score

            if (i + 1) % 10 == 0:
                logger.info(
                    "  ResidualBoosted tuning: %d/%d done, best Brier=%.4f",
                    i + 1,
                    len(sampler),
                    best_so_far,
                )

        if not results:
            raise RuntimeError("All tuning configurations failed")

        # Top 5 by Brier score
        top_k = min(5, len(results))
        sorted_results = sorted(results, key=lambda r: r[1])
        top_results = sorted_results[:top_k]

        logger.info(
            "ResidualBoosted tuning: top-%d Brier range [%.4f, %.4f]",
            top_k,
            top_results[0][1],
            top_results[-1][1],
        )

        # Compute median of each hyperparameter across top-K configs
        _NONE_SENTINEL = 50
        _INT_HP = {"rf_max_depth", "rf_min_samples_leaf"}
        all_hp_names = list(top_results[0][0].keys())

        median_params: dict = {}
        for hp in all_hp_names:
            values = []
            for r in top_results:
                v = r[0][hp]
                if v is None:
                    values.append(_NONE_SENTINEL)
                else:
                    values.append(v)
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
            "ResidualBoosted median-of-top-%d params: %s (best single Brier=%.4f)",
            top_k,
            median_params,
            top_results[0][1],
        )
        self._best_params = median_params
        return median_params

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        params: dict | None = None,
    ) -> None:
        p = params or self._best_params
        lr_params, rf_params = self._split_params(p)

        self._scaler, self._lr_model, self._rf_model = self._fit_composite(
            X_train, y_train, lr_params, rf_params
        )
        logger.info(
            "ResidualBoosted fitted: LR(%s) + RF(%s), alpha=%.2f",
            lr_params,
            rf_params,
            self._alpha,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._predict_composite(
            X, self._scaler, self._lr_model, self._rf_model
        )


# ---------------------------------------------------------------------------
# Pre-computed model wrapper (for ensembles)
# ---------------------------------------------------------------------------


class PrecomputedModel:
    """Wrapper that returns pre-computed probabilities.

    Allows the AnalyticsGenerator to produce diagnostics for an ensemble
    whose predictions have already been computed from multiple sub-models
    with different feature matrices.
    """

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs

    def predict_proba(self, X: object = None) -> np.ndarray:  # noqa: ARG002
        return self._probs

    def brier_score(self, X: object, y: np.ndarray) -> float:  # noqa: ARG002
        return float(np.mean((self._probs - y) ** 2))

    def log_loss(self, X: object, y: np.ndarray) -> float:  # noqa: ARG002
        probs = np.clip(self._probs, 1e-15, 1.0 - 1e-15)
        return -float(np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs)))

    def accuracy_rate(self, X: object, y: np.ndarray) -> float:  # noqa: ARG002
        preds = (self._probs > 0.5).astype(int)
        return float(np.mean(preds == y))


# ---------------------------------------------------------------------------
# Sklearn wrapper for permutation importance
# ---------------------------------------------------------------------------


class _SklearnBrierWrapper:
    """Thin sklearn-compatible wrapper for permutation_importance.

    Provides a no-op ``fit`` to satisfy sklearn's interface check.
    """

    def __init__(self, model: _BenchmarkModelBase) -> None:
        self._model = model

    def fit(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray
    ) -> _SklearnBrierWrapper:
        return self

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        probs = self._model.predict_proba(X)
        return np.column_stack([1 - probs, probs])

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return (self._model.predict_proba(X) > 0.5).astype(int)

    def score(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> float:
        probs = self._model.predict_proba(X)
        return -float(np.mean((probs - y) ** 2))


# ---------------------------------------------------------------------------
# Analytics Generator
# ---------------------------------------------------------------------------


class AnalyticsGenerator:
    """Generates feature importance, SHAP, calibration, and diagnostic plots.

    Parameters
    ----------
    output_dir:
        Root analytics directory.
    """

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def run_feature_importance(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray,
        X_val: np.ndarray | pd.DataFrame,
        y_val: np.ndarray,
        feature_names: list[str],
    ) -> None:
        """Run SHAP, permutation importance, and native feature importance."""
        self._save_native_importance(model, model_name, feature_names)
        self._save_shap(model, model_name, X_train, feature_names)
        self._save_permutation_importance(
            model, model_name, X_val, y_val, feature_names
        )

    def run_diagnostics(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X_in_sample: np.ndarray | pd.DataFrame,
        y_in_sample: np.ndarray,
        X_test: np.ndarray | pd.DataFrame,
        y_test: np.ndarray,
        n_regressors: int,
    ) -> None:
        """Run calibration, accuracy-by-prob, and Brier score diagnostics."""
        self._save_calibration_plot(model, model_name, X_in_sample, y_in_sample, "in_sample")
        self._save_calibration_plot(model, model_name, X_test, y_test, "test")
        self._save_accuracy_by_prob_plot(model, model_name, X_in_sample, y_in_sample, "in_sample")
        self._save_accuracy_by_prob_plot(model, model_name, X_test, y_test, "test")
        self._save_brier_scores(
            model, model_name, X_in_sample, y_in_sample, X_test, y_test, n_regressors
        )

    # --- Native feature importance ---

    def _save_native_importance(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        feature_names: list[str],
    ) -> None:
        inner = model._model
        if hasattr(inner, "feature_importances_"):
            importances = inner.feature_importances_
            label = "Native Feature Importance (MDI)"
        elif hasattr(inner, "named_steps"):
            # Pipeline with LogisticRegression
            importances = np.abs(inner.named_steps["lr"].coef_[0])
            label = "Feature Importance (|coefficient|)"
        elif hasattr(inner, "coef_"):
            importances = np.abs(inner.coef_[0])
            label = "Feature Importance (|coefficient|)"
        else:
            logger.warning("No native importance available for %s", model_name)
            return

        sorted_idx = np.argsort(importances)[::-1]

        path = self._output_dir / f"feature_importance_{model_name}.txt"
        lines = [
            f"{label} — {model_name}",
            "=" * 60,
            f"{'Rank':<6}{'Feature':<50}{'Importance':>12}",
            "-" * 68,
        ]
        for rank, idx in enumerate(sorted_idx, 1):
            lines.append(
                f"{rank:<6}{feature_names[idx]:<50}{importances[idx]:>12.6f}"
            )

        path.write_text("\n".join(lines) + "\n")
        logger.info("Saved native importance to %s", path)

    # --- SHAP ---

    def _save_shap(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X_train: np.ndarray | pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        logger.info("Computing SHAP values for %s...", model_name)

        # Subsample for speed if dataset is large
        max_samples = 500
        if isinstance(X_train, pd.DataFrame):
            X_shap = (
                X_train.sample(n=max_samples, random_state=42)
                if len(X_train) > max_samples
                else X_train
            )
        else:
            if len(X_train) > max_samples:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(X_train), max_samples, replace=False)
                X_shap = X_train[idx]
            else:
                X_shap = X_train

        inner = model._model
        is_pipeline = hasattr(inner, "named_steps")
        is_linear = is_pipeline and hasattr(inner.named_steps.get("lr", None), "coef_")

        if is_linear:
            # For Pipeline(scaler, lr): transform X then explain the LR
            X_scaled = inner.named_steps["scaler"].transform(X_shap)
            explainer = shap.LinearExplainer(
                inner.named_steps["lr"], X_scaled
            )
            shap_values = explainer.shap_values(X_scaled)
            # shap_values is a 2D array for LinearExplainer
            sv_values = shap_values
        else:
            explainer = shap.TreeExplainer(inner)
            shap_values = explainer(X_shap)
            # For binary classification, shap_values may have shape (n, features, 2)
            if len(shap_values.shape) == 3:
                sv_values = shap_values[:, :, 1].values
            elif hasattr(shap_values, "values"):
                sv_values = shap_values.values
            else:
                sv_values = shap_values

        # Save summary plot
        fig_path = self._output_dir / f"shap_{model_name}.png"
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            sv_values,
            X_shap,
            feature_names=feature_names,
            show=False,
            max_display=25,
        )
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved SHAP plot to %s", fig_path)

        # Save top features as text
        mean_abs_shap = np.abs(sv_values).mean(axis=0)
        sorted_idx = np.argsort(mean_abs_shap)[::-1]

        txt_path = self._output_dir / f"shap_{model_name}.txt"
        lines = [
            f"SHAP Feature Importance (mean |SHAP|) — {model_name}",
            "=" * 60,
            f"{'Rank':<6}{'Feature':<50}{'Mean |SHAP|':>12}",
            "-" * 68,
        ]
        for rank, idx in enumerate(sorted_idx, 1):
            lines.append(
                f"{rank:<6}{feature_names[idx]:<50}{mean_abs_shap[idx]:>12.6f}"
            )

        txt_path.write_text("\n".join(lines) + "\n")
        logger.info("Saved SHAP text to %s", txt_path)

    # --- Permutation importance ---

    def _save_permutation_importance(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X_val: np.ndarray | pd.DataFrame,
        y_val: np.ndarray,
        feature_names: list[str],
    ) -> None:
        logger.info("Computing permutation importance for %s...", model_name)

        wrapper = _SklearnBrierWrapper(model)
        # Use the wrapper's score method (neg Brier) directly
        result = permutation_importance(
            wrapper,
            X_val,
            y_val,
            scoring=None,  # uses wrapper.score()
            n_repeats=10,
            random_state=42,
            n_jobs=1,  # n_jobs=-1 causes segfaults with XGBoost on old glibc
        )

        sorted_idx = np.argsort(result.importances_mean)[::-1]

        path = self._output_dir / f"permutation_importance_{model_name}.txt"
        lines = [
            f"Permutation Importance (neg Brier, n_repeats=10) — {model_name}",
            "=" * 72,
            f"{'Rank':<6}{'Feature':<50}{'Mean':>10}{'Std':>10}",
            "-" * 76,
        ]
        for rank, idx in enumerate(sorted_idx, 1):
            lines.append(
                f"{rank:<6}{feature_names[idx]:<50}"
                f"{result.importances_mean[idx]:>10.6f}"
                f"{result.importances_std[idx]:>10.6f}"
            )

        path.write_text("\n".join(lines) + "\n")
        logger.info("Saved permutation importance to %s", path)

    # --- Calibration plot ---

    def _save_calibration_plot(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        split: str,
    ) -> None:
        probs = model.predict_proba(X)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]})

        # Calibration curve
        fraction_positive, mean_predicted = calibration_curve(
            y, probs, n_bins=10, strategy="uniform"
        )
        ax1.plot(mean_predicted, fraction_positive, "s-", label=model_name)
        ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax1.set_xlabel("Mean predicted probability")
        ax1.set_ylabel("Fraction of positives")
        ax1.set_title(f"Calibration Plot — {model_name} ({split})")
        ax1.legend()
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3)

        # Histogram of predicted probabilities
        ax2.hist(probs, bins=20, edgecolor="black", alpha=0.7)
        ax2.set_xlabel("Predicted probability")
        ax2.set_ylabel("Count")
        ax2.set_title("Distribution of predictions")

        plt.tight_layout()
        path = self._output_dir / f"calibration_{model_name}_{split}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved calibration plot to %s", path)

    # --- Accuracy by predicted probability ---

    def _save_accuracy_by_prob_plot(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        split: str,
    ) -> None:
        probs = model.predict_proba(X)
        bins = np.linspace(0, 1, 11)

        midpoints: list[float] = []
        accuracies: list[float] = []
        counts: list[int] = []

        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            if i == len(bins) - 2:
                mask = (probs >= lo) & (probs <= hi)
            else:
                mask = (probs >= lo) & (probs < hi)

            n = int(mask.sum())
            if n == 0:
                midpoints.append((lo + hi) / 2)
                accuracies.append(np.nan)
                counts.append(0)
                continue

            # Predicted winner: if prob > 0.5 → TeamA, else TeamB
            predicted_a_wins = probs[mask] > 0.5
            actual_a_wins = y[mask] == 1
            acc = float((predicted_a_wins == actual_a_wins).mean())

            midpoints.append((lo + hi) / 2)
            accuracies.append(acc)
            counts.append(n)

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Bar chart for accuracy
        bar_width = 0.08
        bars = ax1.bar(
            midpoints, accuracies, width=bar_width, alpha=0.7,
            color="steelblue", edgecolor="black", label="Accuracy",
        )
        ax1.set_xlabel("Predicted probability bin (midpoint)")
        ax1.set_ylabel("Accuracy", color="steelblue")
        ax1.set_ylim(0, 1.05)
        ax1.set_xlim(-0.05, 1.05)
        ax1.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Chance")
        ax1.set_title(
            f"Accuracy by Predicted Probability — {model_name} ({split})"
        )
        ax1.grid(True, alpha=0.3, axis="y")

        # Add count labels on bars
        for bar, count in zip(bars, counts):
            if count > 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    str(count),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax1.legend(loc="upper left")

        plt.tight_layout()
        path = self._output_dir / f"accuracy_by_prob_{model_name}_{split}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved accuracy-by-prob plot to %s", path)

    # --- Brier scores ---

    def _save_brier_scores(
        self,
        model: _BenchmarkModelBase,
        model_name: str,
        X_in_sample: np.ndarray | pd.DataFrame,
        y_in_sample: np.ndarray,
        X_test: np.ndarray | pd.DataFrame,
        y_test: np.ndarray,
        n_regressors: int,
    ) -> None:
        path = self._output_dir / "brier_scores.txt"

        # Write header if file doesn't exist or is empty
        if not path.exists() or path.stat().st_size == 0:
            header = (
                f"{'Model':<25}{'Split':<12}{'# Regr':>8}"
                f"{'Brier Score':>14}{'Accuracy':>12}{'Log Loss':>12}\n"
                f"{'-' * 83}\n"
            )
            path.write_text(header)

        in_brier = model.brier_score(X_in_sample, y_in_sample)
        in_acc = model.accuracy_rate(X_in_sample, y_in_sample)
        in_ll = model.log_loss(X_in_sample, y_in_sample)

        test_brier = model.brier_score(X_test, y_test)
        test_acc = model.accuracy_rate(X_test, y_test)
        test_ll = model.log_loss(X_test, y_test)

        with path.open("a") as f:
            f.write(
                f"{model_name:<25}{'in_sample':<12}{n_regressors:>8}"
                f"{in_brier:>14.6f}{in_acc:>12.4f}{in_ll:>12.6f}\n"
            )
            f.write(
                f"{model_name:<25}{'test':<12}{n_regressors:>8}"
                f"{test_brier:>14.6f}{test_acc:>12.4f}{test_ll:>12.6f}\n"
            )

        logger.info(
            "%s Brier — In-sample: %.4f | Test: %.4f",
            model_name,
            in_brier,
            test_brier,
        )
