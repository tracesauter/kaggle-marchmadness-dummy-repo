"""
tree_ensembles.py — Stage 1 CatBoost models for March Madness 2026.

This module provides:
  - FeatureBuilder: constructs per-team average box-score features from detailed
    regular-season results within a given DayNum window (current season only).
  - _CatBoostSeasonModelBase: shared infrastructure for per-season CatBoost
    models (within-season train/val splitting, hyperparameter tuning,
    full-season retraining, and matchup prediction for Stage 2 features).
  - PointDiffModel: predicts point differential (Team A score - Team B score).
  - PointTotalModel: predicts point total (Team A score + Team B score).

Both models serve as Stage 1 feature generators for the Stage 2 tournament model.

Design decisions:
  - Single combined model for men's and women's data (with ctx_gender indicator).
  - ELO ratings deliberately excluded (kept as a separate, complementary signal).
  - One model instance per season — we are vetting a pipeline, not fitting a
    single pooled model across seasons.
  - Features are per-game averages over a DayNum window; no prior-season carryover.
  - Conference abbreviations are prefixed by gender to avoid namespace collisions
    between men's and women's conferences that happen to share an abbreviation.
  - Game rows use A_/B_ prefixes for focal/opponent features to avoid namespace
    collisions between a team's offensive and defensive stats.

Default workflow (per-season self-tuning):
    from src.models.tree_ensembles import PointDiffModel, PointTotalModel
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    diff_model = PointDiffModel()
    diff_model.fit_season(season=2024, data=loader)
    diff_result = diff_model.predict_matchup(team_a=1234, team_b=1345)

    total_model = PointTotalModel()
    total_model.fit_season(season=2024, data=loader)
    total_result = total_model.predict_matchup(team_a=1234, team_b=1345)

Optional cross-season diagnostic:
    diag = diff_model.tune_and_train(seasons=[2021, 2022, 2023], data=loader)
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.stats import spearmanr

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Box-score column stems (without W/L prefix). Present in detailed results.
_BOX_STEMS: list[str] = [
    "Score",
    "FGM",
    "FGA",
    "FGM3",
    "FGA3",
    "FTM",
    "FTA",
    "OR",
    "DR",
    "Ast",
    "TO",
    "Stl",
    "Blk",
    "PF",
]

# Fraction of the season used for feature construction during tuning.
_FEATURE_CUTOFF_QUANTILE: float = 0.60

# Minimum games a team must have in the feature window to be included.
_MIN_GAMES: int = 3

# CatBoost early stopping patience (rounds without improvement).
_EARLY_STOPPING_ROUNDS: int = 50

# Default CatBoost max iterations when using early stopping.
_MAX_ITERATIONS: int = 2000

# Gender prefix applied to conference abbreviations to avoid collisions.
_GENDER_CONF_PREFIX: dict[str, str] = {"M": "M_", "W": "W_"}

# Minimum season for detailed data by gender.
_DETAILED_MIN_SEASON: dict[str, int] = {"M": 2003, "W": 2010}

# Top fraction of configs to use for median-optimal hyperparameter selection.
_TOP_CONFIG_FRACTION: float = 0.25
_TOP_CONFIG_MIN: int = 3

# All possible target column names (used for feature column exclusion).
_ALL_TARGET_COLS: frozenset[str] = frozenset(
    {"target_point_diff", "target_point_total"}
)

# ---------------------------------------------------------------------------
# FeatureBuilder
# ---------------------------------------------------------------------------


class FeatureBuilder:
    """Computes per-team average box-score features from detailed game results.

    All statistics are per-game averages over the team's games within the
    supplied DayNum window. Features are current-season only; no prior-season
    data is used.

    Parameters
    ----------
    min_games:
        Minimum number of games a team must have played in the window before
        its feature row is included in training/validation data.
    """

    def __init__(self, min_games: int = _MIN_GAMES) -> None:
        self.min_games = min_games

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build_team_features(
        self,
        detailed_games: pd.DataFrame,
        team_conferences: pd.DataFrame,
        gender: str,
        day_num_cutoff: int | None = None,
    ) -> pd.DataFrame:
        """Compute per-team average stats from games up to *day_num_cutoff*.

        Parameters
        ----------
        detailed_games:
            Detailed regular-season results for a **single season**, as
            returned by ``MarchMadnessData.get_regular_season_games(detailed=True)``.
            Must include W* and L* box-score columns plus ``DayNum``,
            ``WTeamID``, ``LTeamID``, ``WLoc``.
        team_conferences:
            Team-to-conference mapping for the **same season**.  Must have
            columns ``TeamID`` and ``ConfAbbrev``.
        gender:
            ``'M'`` or ``'W'``.  Used to prefix conference abbreviations
            (e.g., ``'M_ACC'`` vs ``'W_ACC'``).
        day_num_cutoff:
            Inclusive upper bound on DayNum.  Games with DayNum <= cutoff are
            used.  Pass ``None`` to use all games (full-season retraining).

        Returns
        -------
        pd.DataFrame
            One row per team that has at least ``min_games`` games in the
            window.  Columns: ``TeamID``, ``team_conf``, plus all feature
            columns with ``team_`` and ``opp_`` prefixes and derived metrics.
        """
        games = detailed_games.copy()
        if day_num_cutoff is not None:
            games = games[games["DayNum"] <= day_num_cutoff]

        if games.empty:
            logger.warning("No games available up to DayNum=%s.", day_num_cutoff)
            return pd.DataFrame()

        team_rows = self._unpivot_games(games, gender)
        team_stats = self._aggregate_per_team(team_rows)
        team_stats = self._add_derived_metrics(team_stats)
        team_stats = self._attach_conference(team_stats, team_conferences, gender)
        return team_stats.reset_index(drop=True)

    def build_game_rows(
        self,
        team_features: pd.DataFrame,
        target_games: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        """Build game-level rows pairing team features with point-diff targets.

        For each game in *target_games*, two rows are produced — one from each
        team's perspective — with the ``target_point_diff`` sign flipped for
        the losing team's row.

        Parameters
        ----------
        team_features:
            Output of ``build_team_features``.
        target_games:
            Detailed (or compact) games whose outcomes are the prediction
            targets.  Must include ``WTeamID``, ``LTeamID``, ``WScore``,
            ``LScore``.
        gender:
            Used to set the ``ctx_gender`` feature (0=men, 1=women).

        Returns
        -------
        pd.DataFrame
            Rows with ``A_*`` and ``B_*`` feature columns,
            ``ctx_gender``, and ``target_point_diff``.
        """
        gender_val = 0 if gender == "M" else 1
        feat_idx = team_features.set_index("TeamID")

        rows: list[dict] = []
        for game in target_games.itertuples(index=False):
            w_team = int(game.WTeamID)
            l_team = int(game.LTeamID)
            point_diff = int(game.WScore) - int(game.LScore)

            if w_team not in feat_idx.index or l_team not in feat_idx.index:
                continue

            w_feats = feat_idx.loc[w_team]
            l_feats = feat_idx.loc[l_team]

            rows.append(
                self._make_row(
                    w_feats, l_feats, gender_val, target_point_diff=point_diff
                )
            )
            rows.append(
                self._make_row(
                    l_feats, w_feats, gender_val, target_point_diff=-point_diff
                )
            )

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).reset_index(drop=True)

    def build_game_rows_point_total(
        self,
        team_features: pd.DataFrame,
        target_games: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        """Build game-level rows pairing team features with point-total targets.

        For each game in *target_games*, two rows are produced — one from each
        team's perspective.  Unlike point differential, the point total is
        *symmetric*: both rows share the same target value.

        Parameters
        ----------
        team_features:
            Output of ``build_team_features``.
        target_games:
            Games whose outcomes are targets.  Must include ``WTeamID``,
            ``LTeamID``, ``WScore``, ``LScore``.
        gender:
            Used to set the ``ctx_gender`` feature (0=men, 1=women).

        Returns
        -------
        pd.DataFrame
            Rows with ``A_*`` and ``B_*`` feature columns,
            ``ctx_gender``, and ``target_point_total``.
        """
        gender_val = 0 if gender == "M" else 1
        feat_idx = team_features.set_index("TeamID")

        rows: list[dict] = []
        for game in target_games.itertuples(index=False):
            w_team = int(game.WTeamID)
            l_team = int(game.LTeamID)
            point_total = int(game.WScore) + int(game.LScore)

            if w_team not in feat_idx.index or l_team not in feat_idx.index:
                continue

            w_feats = feat_idx.loc[w_team]
            l_feats = feat_idx.loc[l_team]

            # Both perspectives share the same target (total is symmetric).
            rows.append(
                self._make_row(
                    w_feats, l_feats, gender_val, target_point_total=point_total
                )
            )
            rows.append(
                self._make_row(
                    l_feats, w_feats, gender_val, target_point_total=point_total
                )
            )

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _unpivot_games(self, games: pd.DataFrame, gender: str) -> pd.DataFrame:
        """Convert W*/L* columns into per-team perspective rows.

        Returns a DataFrame with one row per team-game with columns:
        TeamID, opp_TeamID, DayNum, WLoc (from winning team's perspective),
        score, opp_score, and all raw box-score stats for team and opponent.
        """
        present_stems = [s for s in _BOX_STEMS if f"W{s}" in games.columns]

        def _extract(winner_side: bool) -> pd.DataFrame:
            """Extract rows for winner side (True) or loser side (False)."""
            prefix = "W" if winner_side else "L"
            opp_prefix = "L" if winner_side else "W"

            rename = {f"{prefix}{s}": s for s in present_stems}
            opp_rename = {f"{opp_prefix}{s}": f"opp_{s}" for s in present_stems}

            df = games.rename(columns={**rename, **opp_rename}).copy()
            df = df.rename(
                columns={
                    f"{prefix}TeamID": "TeamID",
                    f"{opp_prefix}TeamID": "opp_TeamID",
                }
            )
            df["is_win"] = 1 if winner_side else 0
            if winner_side:
                df["team_loc"] = df["WLoc"].astype(str)
            else:
                loc_map = {"H": "A", "A": "H", "N": "N"}
                df["team_loc"] = df["WLoc"].astype(str).map(loc_map)

            keep_cols = (
                ["TeamID", "opp_TeamID", "DayNum", "is_win", "team_loc"]
                + present_stems
                + [f"opp_{s}" for s in present_stems]
            )
            return df[[c for c in keep_cols if c in df.columns]]

        return pd.concat([_extract(True), _extract(False)], ignore_index=True)

    def _aggregate_per_team(self, team_rows: pd.DataFrame) -> pd.DataFrame:
        """Average raw box-score columns per TeamID; filter by min_games."""
        agg_cols = [
            "Score",
            "FGM",
            "FGA",
            "FGM3",
            "FGA3",
            "FTM",
            "FTA",
            "OR",
            "DR",
            "Ast",
            "TO",
            "Stl",
            "Blk",
            "PF",
            "opp_Score",
            "opp_FGM",
            "opp_FGA",
            "opp_FGM3",
            "opp_FGA3",
            "opp_FTM",
            "opp_FTA",
            "opp_OR",
            "opp_DR",
            "opp_Ast",
            "opp_TO",
            "opp_Stl",
            "opp_Blk",
            "opp_PF",
            "is_win",
        ]
        present = [c for c in agg_cols if c in team_rows.columns]

        grouped = team_rows.groupby("TeamID")
        mean_df = grouped[present].mean()
        count_df = grouped.size().rename("games_played")

        stats = pd.concat([mean_df, count_df], axis=1).reset_index()
        stats = stats[stats["games_played"] >= self.min_games].copy()

        # Rename to team_* / opp_* convention
        rename: dict[str, str] = {}
        for col in present:
            if col == "is_win":
                rename[col] = "win_rate"
            elif col.startswith("opp_"):
                stem = col[4:]
                rename[col] = f"opp_{stem.lower()}_per_game"
            else:
                rename[col] = f"team_{col.lower()}_per_game"

        # Special case: Score -> pts_per_game
        score_col = "team_score_per_game"
        opp_score_col = "opp_score_per_game"
        stats = stats.rename(columns=rename)
        if score_col in stats.columns:
            stats = stats.rename(columns={score_col: "team_pts_per_game"})
        if opp_score_col in stats.columns:
            stats = stats.rename(columns={opp_score_col: "opp_pts_per_game"})

        return stats

    def _add_derived_metrics(self, stats: pd.DataFrame) -> pd.DataFrame:
        """Add efficiency ratios, four factors, pace, possession-adjusted stats."""
        s = stats.copy()

        def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
            return np.where(den > 0, num / den, np.nan)

        # --- Team shooting efficiency ---
        s["team_fg_pct"] = _safe_div(s["team_fgm_per_game"], s["team_fga_per_game"])
        s["team_fg3_pct"] = _safe_div(s["team_fgm3_per_game"], s["team_fga3_per_game"])
        s["team_ft_pct"] = _safe_div(s["team_ftm_per_game"], s["team_fta_per_game"])
        s["team_efg_pct"] = _safe_div(
            s["team_fgm_per_game"] + 0.5 * s["team_fgm3_per_game"],
            s["team_fga_per_game"],
        )
        s["team_ts_pct"] = _safe_div(
            s["team_pts_per_game"],
            2.0 * (s["team_fga_per_game"] + 0.44 * s["team_fta_per_game"]),
        )

        # --- Opponent shooting efficiency ---
        s["opp_fg_pct"] = _safe_div(s["opp_fgm_per_game"], s["opp_fga_per_game"])
        s["opp_fg3_pct"] = _safe_div(s["opp_fgm3_per_game"], s["opp_fga3_per_game"])
        s["opp_ft_pct"] = _safe_div(s["opp_ftm_per_game"], s["opp_fta_per_game"])
        s["opp_efg_pct"] = _safe_div(
            s["opp_fgm_per_game"] + 0.5 * s["opp_fgm3_per_game"],
            s["opp_fga_per_game"],
        )
        s["opp_ts_pct"] = _safe_div(
            s["opp_pts_per_game"],
            2.0 * (s["opp_fga_per_game"] + 0.44 * s["opp_fta_per_game"]),
        )

        # --- Four Factors — offensive ---
        team_poss_denom = (
            s["team_fga_per_game"]
            + 0.44 * s["team_fta_per_game"]
            + s["team_to_per_game"]
        )
        s["team_off_tov_pct"] = _safe_div(s["team_to_per_game"], team_poss_denom)
        s["team_off_orb_pct"] = _safe_div(
            s["team_or_per_game"],
            s["team_or_per_game"] + s["opp_dr_per_game"],
        )
        s["team_off_ft_rate"] = _safe_div(
            s["team_fta_per_game"], s["team_fga_per_game"]
        )

        # --- Four Factors — defensive (opponent's attacking stats vs. this team) ---
        opp_poss_denom = (
            s["opp_fga_per_game"] + 0.44 * s["opp_fta_per_game"] + s["opp_to_per_game"]
        )
        s["team_def_tov_pct"] = _safe_div(s["opp_to_per_game"], opp_poss_denom)
        s["team_def_orb_pct"] = _safe_div(
            s["opp_or_per_game"],
            s["opp_or_per_game"] + s["team_dr_per_game"],
        )
        s["team_def_ft_rate"] = _safe_div(s["opp_fta_per_game"], s["opp_fga_per_game"])
        s["team_def_efg_pct"] = s["opp_efg_pct"].copy()

        # --- Pace & possession-adjusted ratings ---
        s["team_possessions_per_game"] = (
            s["team_fga_per_game"]
            - s["team_or_per_game"]
            + s["team_to_per_game"]
            + 0.44 * s["team_fta_per_game"]
        )
        s["opp_possessions_per_game"] = (
            s["opp_fga_per_game"]
            - s["opp_or_per_game"]
            + s["opp_to_per_game"]
            + 0.44 * s["opp_fta_per_game"]
        )

        s["team_off_rating"] = _safe_div(
            100.0 * s["team_pts_per_game"], s["team_possessions_per_game"]
        )
        s["team_def_rating"] = _safe_div(
            100.0 * s["opp_pts_per_game"], s["opp_possessions_per_game"]
        )
        s["team_net_rating"] = s["team_off_rating"] - s["team_def_rating"]

        # --- Rebounding totals ---
        s["team_total_reb_per_game"] = s["team_or_per_game"] + s["team_dr_per_game"]
        s["opp_total_reb_per_game"] = s["opp_or_per_game"] + s["opp_dr_per_game"]

        return s

    def _attach_conference(
        self,
        stats: pd.DataFrame,
        team_conferences: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        """Merge conference abbreviation onto the stats DataFrame."""
        prefix = _GENDER_CONF_PREFIX[gender]
        conf = team_conferences[["TeamID", "ConfAbbrev"]].copy()
        conf["team_conf"] = prefix + conf["ConfAbbrev"].astype(str)

        merged = stats.merge(conf[["TeamID", "team_conf"]], on="TeamID", how="left")
        missing = merged["team_conf"].isna().sum()
        if missing:
            logger.debug(
                "%d team(s) have no conference mapping — assigning 'UNKNOWN'.", missing
            )
            merged["team_conf"] = merged["team_conf"].fillna(f"{prefix}UNKNOWN")

        return merged

    @staticmethod
    def _make_row(
        focal: pd.Series,
        opp: pd.Series,
        gender_val: int,
        **targets: float | int,
    ) -> dict:
        """Build a single training row from focal and opponent feature Series.

        All focal team features are prefixed with ``A_`` and all opponent
        team features with ``B_``.  Target columns are passed as keyword
        arguments (e.g., ``target_point_diff=5`` or ``target_point_total=140``).
        """
        row: dict = {}

        for col in focal.index:
            if col == "TeamID":
                continue
            row[f"A_{col}"] = focal[col]

        for col in opp.index:
            if col == "TeamID":
                continue
            row[f"B_{col}"] = opp[col]

        row["ctx_gender"] = gender_val
        row.update(targets)

        return row


# ---------------------------------------------------------------------------
# _CatBoostSeasonModelBase
# ---------------------------------------------------------------------------


class _CatBoostSeasonModelBase:
    """Shared infrastructure for per-season CatBoost models.

    Subclasses must define:
      - ``_target_col``: name of the target column (e.g., "target_point_diff").
      - ``_make_game_rows(team_features, target_games, gender)``: build game
        rows with the appropriate target.
      - ``predict_matchup(team_a, team_b)``: return model predictions.
    """

    _DEFAULT_PARAMS: dict = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3,
        "subsample": 0.8,
        "colsample_bylevel": 0.8,
        "iterations": _MAX_ITERATIONS,
        "early_stopping_rounds": _EARLY_STOPPING_ROUNDS,
        "random_seed": 42,
        "verbose": 0,
        "allow_writing_files": False,
        "thread_count": 4,
    }

    _PARAM_GRID: dict[str, list] = {
        "learning_rate": [0.01, 0.05, 0.1],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bylevel": [0.7, 0.8, 1.0],
    }

    # Subclasses must override.
    _target_col: str = ""

    def __init__(
        self,
        catboost_params: dict | None = None,
        min_games: int = _MIN_GAMES,
        n_random_configs: int = 12,
    ) -> None:
        self._params: dict = {**self._DEFAULT_PARAMS, **(catboost_params or {})}
        self._builder = FeatureBuilder(min_games=min_games)
        self._n_random_configs = n_random_configs

        # Per-season state set by fit_season.
        self._model: CatBoostRegressor | None = None
        self._season_features: pd.DataFrame | None = None
        self._season: int | None = None
        self._cat_feature_names: list[str] = [
            "A_team_conf",
            "B_team_conf",
            "ctx_gender",
        ]
        self._last_tune_diagnostics: dict | None = None

    # ------------------------------------------------------------------
    # Abstract methods (subclasses must implement)
    # ------------------------------------------------------------------

    def _make_game_rows(
        self,
        team_features: pd.DataFrame,
        target_games: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        """Build game-level rows with the model-specific target column."""
        raise NotImplementedError

    def predict_matchup(self, team_a: int, team_b: int) -> dict:
        """Predict for a hypothetical matchup. Subclasses implement."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Public interface (shared)
    # ------------------------------------------------------------------

    def build_features(
        self,
        season: int,
        gender: str,
        detailed_games: pd.DataFrame,
        team_conferences: pd.DataFrame,
        day_num_cutoff: int | None = None,
    ) -> pd.DataFrame:
        """Compute per-team average stats from games up to *day_num_cutoff*."""
        logger.debug(
            "Building features for season=%d gender=%s cutoff=%s.",
            season,
            gender,
            day_num_cutoff,
        )
        return self._builder.build_team_features(
            detailed_games=detailed_games,
            team_conferences=team_conferences,
            gender=gender,
            day_num_cutoff=day_num_cutoff,
        )

    def build_training_data(
        self,
        season: int,
        gender: str,
        detailed_games: pd.DataFrame,
        team_conferences: pd.DataFrame,
        feature_cutoff_day: int,
        target_games: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build game-level rows with team features and the model's target."""
        team_features = self.build_features(
            season=season,
            gender=gender,
            detailed_games=detailed_games,
            team_conferences=team_conferences,
            day_num_cutoff=feature_cutoff_day,
        )
        if team_features.empty:
            return pd.DataFrame()

        return self._make_game_rows(
            team_features=team_features,
            target_games=target_games,
            gender=gender,
        )

    def tune_and_train(
        self,
        seasons: list[int],
        data: MarchMadnessData,
        n_random_configs: int | None = None,
        random_seed: int = 42,
    ) -> dict:
        """Run hyperparameter search across multiple seasons (diagnostic tool).

        For each season and each hyperparameter configuration:
        1. Compute team features from the first 60% of the season (by DayNum).
        2. Evaluate validation RMSE on the remaining 40% of games.
        3. Track the best configuration per season and across seasons.

        Returns
        -------
        dict
            Best hyperparameters (median-optimal across seasons), plus per-season
            diagnostics under key ``'season_diagnostics'``.
        """
        n_cfgs = n_random_configs or self._n_random_configs
        rng = np.random.default_rng(random_seed)
        configs = self._sample_configs(n_cfgs, rng)

        season_diagnostics: list[dict] = []
        config_rmses: dict[int, list[float]] = {i: [] for i in range(len(configs))}
        config_spearman: dict[int, list[float]] = {i: [] for i in range(len(configs))}

        for season in seasons:
            diag = self._tune_single_season(season, data, configs)
            season_diagnostics.append(diag)
            for cfg_idx, rmse in diag["config_rmses"].items():
                config_rmses[cfg_idx].append(rmse)
            for cfg_idx, rho in diag["config_spearman"].items():
                config_spearman[cfg_idx].append(rho)

        # Median RMSE across seasons per config.
        median_rmses = {
            cfg_idx: float(np.median(rmses))
            for cfg_idx, rmses in config_rmses.items()
            if rmses
        }
        best_cfg_idx = min(median_rmses, key=median_rmses.__getitem__)
        best_config = configs[best_cfg_idx]

        # Median optimal iteration count across seasons.
        best_iterations_per_season = [
            d["config_best_iterations"].get(best_cfg_idx, _MAX_ITERATIONS)
            for d in season_diagnostics
        ]
        median_iterations = int(np.median(best_iterations_per_season))

        best_params = {
            **self._DEFAULT_PARAMS,
            **best_config,
            "iterations": median_iterations,
            "early_stopping_rounds": None,
        }

        best_median_spearman = (
            float(np.median(config_spearman[best_cfg_idx]))
            if config_spearman[best_cfg_idx]
            else float("nan")
        )

        logger.info(
            "Cross-season tuning complete. Best config: %s  Median RMSE: %.4f  "
            "Median Spearman: %.4f  Median iterations: %d",
            best_config,
            median_rmses[best_cfg_idx],
            best_median_spearman,
            median_iterations,
        )

        return {
            "best_params": best_params,
            "best_config": best_config,
            "median_rmse": median_rmses[best_cfg_idx],
            "median_spearman": best_median_spearman,
            "median_iterations": median_iterations,
            "all_config_median_rmses": median_rmses,
            "season_diagnostics": season_diagnostics,
        }

    def fit_season(
        self,
        season: int,
        data: MarchMadnessData,
        params: dict | None = None,
    ) -> None:
        """Fit the model for a single season.

        If *params* is ``None`` (default), runs per-season self-tuning:
        1. Evaluate ``n_random_configs`` hyperparameter configurations on a
           60/40 temporal train/validation split within this season.
        2. Select median-optimal hyperparameters from the top-performing
           configurations (top 25% or top 3, whichever is larger).
        3. Retrain on full regular-season data with those parameters.

        If *params* is provided, those parameters are used directly.
        """
        d = data.march_madness_data
        if d is None:
            raise RuntimeError("Data not loaded.")

        if params is None:
            params = self._self_tune_season(season, data)

        # Build full-season features and training rows.
        rows_list: list[pd.DataFrame] = []
        full_features_list: list[pd.DataFrame] = []

        for gender in ("M", "W"):
            detailed = self._get_detailed_season(gender, season, data)
            if detailed is None:
                continue

            conf_df = self._get_season_conferences(gender, season, data)
            reg_games = detailed[detailed["DayNum"] <= 132]

            full_feats = self.build_features(
                season=season,
                gender=gender,
                detailed_games=reg_games,
                team_conferences=conf_df,
                day_num_cutoff=None,
            )
            if not full_feats.empty:
                full_features_list.append(full_feats)

            game_rows = self._make_game_rows(
                team_features=full_feats,
                target_games=reg_games,
                gender=gender,
            )
            if not game_rows.empty:
                rows_list.append(game_rows)

        if not rows_list:
            raise ValueError(f"No training data available for season={season}.")

        train_df = pd.concat(rows_list, ignore_index=True)
        self._season_features = (
            pd.concat(full_features_list, ignore_index=True)
            if full_features_list
            else pd.DataFrame()
        )
        self._season = season

        # Fit CatBoost on full data.
        feature_cols, cat_indices = self._get_feature_cols_and_cat_indices(train_df)
        X = train_df[feature_cols]
        y = train_df[self._target_col].astype(float)

        fit_params = {k: v for k, v in params.items() if v is not None}
        fit_params.setdefault("verbose", 0)

        self._model = CatBoostRegressor(**fit_params)
        train_pool = Pool(X, y, cat_features=cat_indices)
        self._model.fit(train_pool)

        logger.info(
            "fit_season: season=%d, target=%s, training rows=%d, "
            "features=%d, iterations=%s.",
            season,
            self._target_col,
            len(train_df),
            len(feature_cols),
            self._model.tree_count_,
        )

    def get_season_team_features(self) -> pd.DataFrame:
        """Return the full-season team feature DataFrame for the fitted season."""
        self._require_fitted()
        return self._season_features.copy()

    def get_feature_importances(self) -> pd.DataFrame:
        """Return feature importances from the fitted CatBoost model."""
        self._require_fitted()
        assert self._model is not None
        names = self._model.feature_names_
        importances = self._model.get_feature_importance()
        return (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def get_last_tune_diagnostics(self) -> dict | None:
        """Return diagnostics from the most recent per-season tuning run."""
        return self._last_tune_diagnostics

    # ------------------------------------------------------------------
    # Private helpers (shared)
    # ------------------------------------------------------------------

    def _self_tune_season(self, season: int, data: MarchMadnessData) -> dict:
        """Tune hyperparameters within a single season's 60/40 split."""
        rng = np.random.default_rng(self._params.get("random_seed", 42))
        configs = self._sample_configs(self._n_random_configs, rng)

        diag = self._tune_single_season(season, data, configs)
        self._last_tune_diagnostics = diag

        if not diag["config_rmses"]:
            logger.warning(
                "Season=%d: tuning produced no results; using default params.", season
            )
            return {
                **self._DEFAULT_PARAMS,
                "early_stopping_rounds": None,
            }

        sorted_configs = sorted(diag["config_rmses"].items(), key=lambda x: x[1])
        n_top = max(_TOP_CONFIG_MIN, int(len(sorted_configs) * _TOP_CONFIG_FRACTION))
        top_configs = sorted_configs[:n_top]
        top_indices = [idx for idx, _ in top_configs]

        logger.info(
            "Season=%d self-tuning: %d configs evaluated, top %d selected "
            "(best RMSE=%.4f, worst-in-top RMSE=%.4f).",
            season,
            len(sorted_configs),
            len(top_indices),
            top_configs[0][1],
            top_configs[-1][1],
        )

        median_params: dict = {}
        for param_name in self._PARAM_GRID:
            values = [configs[idx][param_name] for idx in top_indices]
            if isinstance(values[0], float):
                median_params[param_name] = float(np.median(values))
            else:
                median_params[param_name] = int(np.median(values))

        top_iterations = [
            diag["config_best_iterations"].get(idx, _MAX_ITERATIONS)
            for idx in top_indices
        ]
        median_iterations = int(np.median(top_iterations))

        best_params = {
            **self._DEFAULT_PARAMS,
            **median_params,
            "iterations": median_iterations,
            "early_stopping_rounds": None,
        }

        logger.info(
            "Season=%d self-tuning selected: %s  iterations=%d",
            season,
            median_params,
            median_iterations,
        )

        return best_params

    def _tune_single_season(
        self,
        season: int,
        data: MarchMadnessData,
        configs: list[dict],
    ) -> dict:
        """Run all configs on one season; return per-config RMSE and diagnostics."""
        train_df, val_df = self._build_season_train_val(season, data)
        if train_df.empty or val_df.empty:
            logger.warning("Season=%d: insufficient data for tuning; skipping.", season)
            return {
                "season": season,
                "config_rmses": {},
                "config_best_iterations": {},
                "config_spearman": {},
                "config_sign_acc": {},
                "val_target_std": float("nan"),
                "n_train": 0,
                "n_val": 0,
            }

        feature_cols, cat_indices = self._get_feature_cols_and_cat_indices(
            pd.concat([train_df, val_df], ignore_index=True)
        )

        X_train = train_df[feature_cols]
        y_train = train_df[self._target_col].astype(float)
        X_val = val_df[feature_cols]
        y_val = val_df[self._target_col].astype(float)

        train_pool = Pool(X_train, y_train, cat_features=cat_indices)
        val_pool = Pool(X_val, y_val, cat_features=cat_indices)

        val_target_std = float(y_val.std())

        config_rmses: dict[int, float] = {}
        config_best_iterations: dict[int, int] = {}
        config_spearman: dict[int, float] = {}
        config_sign_acc: dict[int, float] = {}

        for cfg_idx, config in enumerate(configs):
            params = {
                **self._DEFAULT_PARAMS,
                **config,
                "iterations": _MAX_ITERATIONS,
                "early_stopping_rounds": _EARLY_STOPPING_ROUNDS,
                "verbose": 0,
            }
            model = CatBoostRegressor(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train_pool, eval_set=val_pool)

            preds = model.predict(val_pool)
            rmse = float(np.sqrt(np.mean((preds - y_val.values) ** 2)))
            rho = float(spearmanr(preds, y_val.values).statistic)
            sign_acc = float(np.mean(np.sign(preds) == np.sign(y_val.values)))
            config_rmses[cfg_idx] = rmse
            config_best_iterations[cfg_idx] = model.best_iteration_ or _MAX_ITERATIONS
            config_spearman[cfg_idx] = rho
            config_sign_acc[cfg_idx] = sign_acc

            logger.debug(
                "Season=%d config=%d RMSE=%.4f spearman=%.4f sign_acc=%.4f best_iter=%d",
                season,
                cfg_idx,
                rmse,
                rho,
                sign_acc,
                config_best_iterations[cfg_idx],
            )

        best_cfg = min(config_rmses, key=config_rmses.__getitem__)
        logger.info(
            "Season=%d tuning done (%s). Best config idx=%d RMSE=%.4f spearman=%.4f "
            "iter=%d (train rows=%d val rows=%d, val target std=%.2f).",
            season,
            self._target_col,
            best_cfg,
            config_rmses[best_cfg],
            config_spearman[best_cfg],
            config_best_iterations[best_cfg],
            len(train_df),
            len(val_df),
            val_target_std,
        )

        return {
            "season": season,
            "config_rmses": config_rmses,
            "config_best_iterations": config_best_iterations,
            "config_spearman": config_spearman,
            "config_sign_acc": config_sign_acc,
            "val_target_std": val_target_std,
            "n_train": len(train_df),
            "n_val": len(val_df),
        }

    def _build_season_train_val(
        self, season: int, data: MarchMadnessData
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build train and validation DataFrames for one season."""
        rows_train: list[pd.DataFrame] = []
        rows_val: list[pd.DataFrame] = []

        for gender in ("M", "W"):
            detailed = self._get_detailed_season(gender, season, data)
            if detailed is None:
                continue

            conf_df = self._get_season_conferences(gender, season, data)
            reg_games = detailed[detailed["DayNum"] <= 132]

            cutoff = int(reg_games["DayNum"].quantile(_FEATURE_CUTOFF_QUANTILE))

            train_games = reg_games[reg_games["DayNum"] <= cutoff]
            val_games = reg_games[reg_games["DayNum"] > cutoff]

            if train_games.empty or val_games.empty:
                continue

            train_data = self.build_training_data(
                season=season,
                gender=gender,
                detailed_games=reg_games,
                team_conferences=conf_df,
                feature_cutoff_day=cutoff,
                target_games=train_games,
            )
            val_data = self.build_training_data(
                season=season,
                gender=gender,
                detailed_games=reg_games,
                team_conferences=conf_df,
                feature_cutoff_day=cutoff,
                target_games=val_games,
            )

            if not train_data.empty:
                rows_train.append(train_data)
            if not val_data.empty:
                rows_val.append(val_data)

        train_df = (
            pd.concat(rows_train, ignore_index=True) if rows_train else pd.DataFrame()
        )
        val_df = pd.concat(rows_val, ignore_index=True) if rows_val else pd.DataFrame()
        return train_df, val_df

    def _get_detailed_season(
        self, gender: str, season: int, data: MarchMadnessData
    ) -> pd.DataFrame | None:
        """Return detailed games for one gender/season, or None if unavailable."""
        min_season = _DETAILED_MIN_SEASON[gender]
        if season < min_season:
            logger.debug(
                "Gender=%s season=%d: detailed data not available (min=%d); skipping.",
                gender,
                season,
                min_season,
            )
            return None

        d = data.march_madness_data
        assert d is not None
        detailed_all = d.m_reg_detailed if gender == "M" else d.w_reg_detailed
        season_data = detailed_all[detailed_all["Season"] == season]

        if season_data.empty:
            logger.warning(
                "Gender=%s season=%d: no detailed game data found.", gender, season
            )
            return None

        return season_data.copy().reset_index(drop=True)

    def _get_season_conferences(
        self, gender: str, season: int, data: MarchMadnessData
    ) -> pd.DataFrame:
        """Return conference mapping for one gender/season."""
        d = data.march_madness_data
        assert d is not None
        conf_all = d.m_team_conferences if gender == "M" else d.w_team_conferences
        return conf_all[conf_all["Season"] == season][["TeamID", "ConfAbbrev"]].copy()

    def _get_feature_cols_and_cat_indices(
        self, df: pd.DataFrame
    ) -> tuple[list[str], list[int]]:
        """Return ordered feature columns and CatBoost categorical feature indices."""
        exclude = _ALL_TARGET_COLS | {"TeamID", "opp_TeamID"}
        feature_cols = [c for c in df.columns if c not in exclude]
        cat_indices = [
            i for i, c in enumerate(feature_cols) if c in self._cat_feature_names
        ]
        return feature_cols, cat_indices

    def _sample_configs(self, n: int, rng: np.random.Generator) -> list[dict]:
        """Sample n random hyperparameter configurations from the grid."""
        configs: list[dict] = []
        grid = self._PARAM_GRID
        for _ in range(n):
            cfg = {k: rng.choice(v).item() for k, v in grid.items()}
            configs.append(cfg)
        return configs

    def _require_fitted(self) -> None:
        if self._model is None or self._season_features is None:
            raise RuntimeError(
                "Model not fitted. Call fit_season() before accessing predictions."
            )


# ---------------------------------------------------------------------------
# PointDiffModel
# ---------------------------------------------------------------------------


class PointDiffModel(_CatBoostSeasonModelBase):
    """CatBoost point differential model — one instance per season.

    Predicts the signed point differential (Team A score - Team B score).
    Antisymmetric: ``predict(A,B) ≈ -predict(B,A)``.

    Parameters
    ----------
    catboost_params:
        Override default CatBoost parameters.
    min_games:
        Minimum games in the feature window for a team to be included.
    n_random_configs:
        Number of random hyperparameter configurations for self-tuning.
    """

    _target_col: str = "target_point_diff"

    def _make_game_rows(
        self,
        team_features: pd.DataFrame,
        target_games: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        return self._builder.build_game_rows(team_features, target_games, gender)

    def predict_matchup(self, team_a: int, team_b: int) -> dict:
        """Predict point differential for a hypothetical matchup.

        Returns
        -------
        dict with keys:
            - ``tree_pred_point_diff``: predicted diff (A score - B score)
            - ``tree_pred_point_diff_abs``: absolute value
            - ``tree_pred_point_diff_reverse``: predicted diff from B's perspective
        """
        self._require_fitted()
        feat_idx = self._season_features.set_index("TeamID")

        if team_a not in feat_idx.index:
            raise ValueError(f"team_a={team_a} not in season features.")
        if team_b not in feat_idx.index:
            raise ValueError(f"team_b={team_b} not in season features.")

        a_feats = feat_idx.loc[team_a]
        b_feats = feat_idx.loc[team_b]

        gender_val = 0 if str(a_feats["team_conf"]).startswith("M_") else 1

        row_ab = self._builder._make_row(
            a_feats, b_feats, gender_val, target_point_diff=0
        )
        row_ba = self._builder._make_row(
            b_feats, a_feats, gender_val, target_point_diff=0
        )

        df = pd.DataFrame([row_ab, row_ba])
        feature_cols, cat_indices = self._get_feature_cols_and_cat_indices(df)
        X = df[feature_cols]
        pool = Pool(X, cat_features=cat_indices)

        preds = self._model.predict(pool)
        return {
            "tree_pred_point_diff": float(preds[0]),
            "tree_pred_point_diff_abs": abs(float(preds[0])),
            "tree_pred_point_diff_reverse": float(preds[1]),
        }


# ---------------------------------------------------------------------------
# PointTotalModel
# ---------------------------------------------------------------------------


class PointTotalModel(_CatBoostSeasonModelBase):
    """CatBoost point total model — one instance per season.

    Predicts the total points scored by both teams (Team A score + Team B score).
    Symmetric: ``predict(A,B) ≈ predict(B,A)`` since the total is the same
    regardless of which team is focal.

    Trained per season on regular-season detailed results.  Its predictions
    serve as Stage 2 features alongside PointDiffModel (providing information
    about expected game pace and combined scoring environment).

    Parameters
    ----------
    catboost_params:
        Override default CatBoost parameters.
    min_games:
        Minimum games in the feature window for a team to be included.
    n_random_configs:
        Number of random hyperparameter configurations for self-tuning.
    """

    _target_col: str = "target_point_total"

    def _make_game_rows(
        self,
        team_features: pd.DataFrame,
        target_games: pd.DataFrame,
        gender: str,
    ) -> pd.DataFrame:
        return self._builder.build_game_rows_point_total(
            team_features, target_games, gender
        )

    def predict_matchup(self, team_a: int, team_b: int) -> dict:
        """Predict total points for a hypothetical matchup.

        Returns
        -------
        dict with keys:
            - ``tree_pred_point_total``: predicted total from A's perspective
            - ``tree_pred_point_total_reverse``: predicted total from B's
              perspective (should be approximately equal to the forward
              prediction since totals are symmetric)
        """
        self._require_fitted()
        feat_idx = self._season_features.set_index("TeamID")

        if team_a not in feat_idx.index:
            raise ValueError(f"team_a={team_a} not in season features.")
        if team_b not in feat_idx.index:
            raise ValueError(f"team_b={team_b} not in season features.")

        a_feats = feat_idx.loc[team_a]
        b_feats = feat_idx.loc[team_b]

        gender_val = 0 if str(a_feats["team_conf"]).startswith("M_") else 1

        row_ab = self._builder._make_row(
            a_feats, b_feats, gender_val, target_point_total=0
        )
        row_ba = self._builder._make_row(
            b_feats, a_feats, gender_val, target_point_total=0
        )

        df = pd.DataFrame([row_ab, row_ba])
        feature_cols, cat_indices = self._get_feature_cols_and_cat_indices(df)
        X = df[feature_cols]
        pool = Pool(X, cat_features=cat_indices)

        preds = self._model.predict(pool)
        return {
            "tree_pred_point_total": float(preds[0]),
            "tree_pred_point_total_reverse": float(preds[1]),
        }


# ---------------------------------------------------------------------------
# Entry point — end-to-end demo and sanity checks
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

    counts = [0, 0]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        counts[0 if condition else 1] += 1

    # ==================================================================
    # PointDiffModel — Per-Season Self-Tuning (2024)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  PointDiffModel — Per-Season Self-Tuning (2024)")
    print(f"{'=' * 60}\n")

    diff_model = PointDiffModel(n_random_configs=12)
    diff_model.fit_season(season=2024, data=loader)

    print("\nFeature importances (top 20):")
    importances = diff_model.get_feature_importances()
    print(importances.head(20).to_string(index=False))

    tune_diag = diff_model.get_last_tune_diagnostics()
    if tune_diag and tune_diag["config_rmses"]:
        best_cfg = min(
            tune_diag["config_rmses"], key=tune_diag["config_rmses"].__getitem__
        )
        best_rmse = tune_diag["config_rmses"][best_cfg]
        best_spearman = tune_diag["config_spearman"][best_cfg]
        best_sign_acc = tune_diag["config_sign_acc"][best_cfg]
        val_std = tune_diag["val_target_std"]
        print("\nSelf-tuning validation results:")
        print(f"  RMSE:                        {best_rmse:.4f}")
        print(f"  Val target point diff std:   {val_std:.4f}")
        print(f"  Spearman rank correlation:   {best_spearman:.4f}")
        print(f"  Sign accuracy (winner pred): {best_sign_acc:.4f}")

    # ------------------------------------------------------------------
    # PointDiffModel sanity checks
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  PointDiffModel — Sanity Checks")
    print(f"{'=' * 60}\n")

    team_feats = diff_model.get_season_team_features()

    _check("Team features non-empty", not team_feats.empty, f"{len(team_feats)} teams")

    numeric_cols = team_feats.select_dtypes(include=[np.number]).columns.tolist()
    nan_counts = team_feats[numeric_cols].isna().sum()
    high_nan = nan_counts[nan_counts > len(team_feats) * 0.05]
    _check(
        "No high-NaN feature columns (>5% missing)",
        len(high_nan) == 0,
        f"problem cols: {high_nan.to_dict()}" if len(high_nan) else "",
    )

    men_teams = team_feats[team_feats["team_conf"].str.startswith("M_")][
        "TeamID"
    ].tolist()
    if len(men_teams) >= 2:
        feat_idx = team_feats.set_index("TeamID")
        sample_row = FeatureBuilder._make_row(
            feat_idx.loc[men_teams[0]],
            feat_idx.loc[men_teams[1]],
            0,
            target_point_diff=5,
        )
        a_cols = {c for c in sample_row if c.startswith("A_")}
        b_cols = {c for c in sample_row if c.startswith("B_")}
        a_stems = {c[2:] for c in a_cols}
        b_stems = {c[2:] for c in b_cols}
        _check(
            "A_/B_ prefixed columns are structurally parallel",
            a_stems == b_stems,
            f"|A|={len(a_cols)} |B|={len(b_cols)}",
        )
        other_cols = {
            c
            for c in sample_row
            if not c.startswith("A_")
            and not c.startswith("B_")
            and c not in ("ctx_gender", "target_point_diff")
        }
        _check(
            "No unprefixed feature columns (all A_/B_ or ctx_*)",
            len(other_cols) == 0,
            f"unexpected: {other_cols}" if other_cols else "",
        )

    # Symmetry: predict(A,B) ≈ -predict(B,A).
    if len(men_teams) >= 2:
        t_a, t_b = men_teams[0], men_teams[1]
        pred_ab = diff_model.predict_matchup(t_a, t_b)
        pred_ba = diff_model.predict_matchup(t_b, t_a)
        diff_ab = pred_ab["tree_pred_point_diff"]
        diff_ba = pred_ba["tree_pred_point_diff"]
        sym_error = abs(diff_ab + diff_ba)
        _check(
            "Symmetry: pred(A,B) ≈ -pred(B,A)",
            sym_error < 3.0,
            f"diff_ab={diff_ab:.2f}  diff_ba={diff_ba:.2f}  error={sym_error:.2f}",
        )
        _check(
            "Internal reverse prediction consistent",
            abs(pred_ab["tree_pred_point_diff_reverse"] - diff_ba) < 1e-4,
        )

    # No NaN predictions (spot-check 50 pairs).
    sample_teams = men_teams[:25] if len(men_teams) >= 25 else men_teams
    nan_preds = 0
    for i in range(len(sample_teams) - 1):
        result = diff_model.predict_matchup(sample_teams[i], sample_teams[i + 1])
        if np.isnan(result["tree_pred_point_diff"]):
            nan_preds += 1
    _check(
        f"No NaN predictions (checked {len(sample_teams) - 1} pairs)",
        nan_preds == 0,
        f"{nan_preds} NaN predictions" if nan_preds else "",
    )

    # Validation RMSE from self-tuning diagnostics.
    if tune_diag and tune_diag["config_rmses"]:
        best_rmse = min(tune_diag["config_rmses"].values())
        _check(
            "Self-tuning validation RMSE <= 15",
            best_rmse <= 15.0,
            f"RMSE={best_rmse:.4f}",
        )
        best_spearman = tune_diag["config_spearman"][best_cfg]
        best_sign_acc = tune_diag["config_sign_acc"][best_cfg]
        val_std = tune_diag["val_target_std"]
        _check(
            "Self-tuning validation Spearman > 0.3",
            best_spearman > 0.3,
            f"Spearman={best_spearman:.4f}",
        )
        _check(
            "Self-tuning validation sign accuracy > 0.55",
            best_sign_acc > 0.55,
            f"Sign accuracy={best_sign_acc:.4f}",
        )
        _check(
            "Self-tuning validation target std reasonable",
            val_std > 0.0,
            f"Target std={val_std:.4f}",
        )

    # Verify on additional seasons.
    for extra_season in [2022, 2019]:
        try:
            extra_model = PointDiffModel(n_random_configs=8)
            extra_model.fit_season(season=extra_season, data=loader)
            extra_feats = extra_model.get_season_team_features()
            extra_diag = extra_model.get_last_tune_diagnostics()
            if extra_diag and extra_diag["config_rmses"]:
                extra_best_cfg = min(
                    extra_diag["config_rmses"],
                    key=extra_diag["config_rmses"].__getitem__,
                )
                extra_best_rmse = extra_diag["config_rmses"][extra_best_cfg]
                extra_spearman = extra_diag["config_spearman"][extra_best_cfg]
                extra_sign_acc = extra_diag["config_sign_acc"][extra_best_cfg]
                extra_val_std = extra_diag["val_target_std"]
                detail = (
                    f"{len(extra_feats)} teams, val RMSE={extra_best_rmse:.4f}, "
                    f"val std={extra_val_std:.4f}, spearman={extra_spearman:.4f}, "
                    f"sign_acc={extra_sign_acc:.4f}"
                )
            else:
                detail = f"{len(extra_feats)} teams, no tuning diagnostics"
            _check(
                f"PointDiffModel fit_season succeeds for season={extra_season}",
                not extra_feats.empty,
                detail,
            )
        except Exception as exc:  # noqa: BLE001
            _check(
                f"PointDiffModel fit_season succeeds for season={extra_season}",
                False,
                str(exc),
            )

    # ==================================================================
    # PointTotalModel — Per-Season Self-Tuning (2024)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  PointTotalModel — Per-Season Self-Tuning (2024)")
    print(f"{'=' * 60}\n")

    total_model = PointTotalModel(n_random_configs=12)
    total_model.fit_season(season=2024, data=loader)

    print("\nFeature importances (top 20):")
    total_importances = total_model.get_feature_importances()
    print(total_importances.head(20).to_string(index=False))

    total_tune_diag = total_model.get_last_tune_diagnostics()
    if total_tune_diag and total_tune_diag["config_rmses"]:
        total_best_cfg = min(
            total_tune_diag["config_rmses"],
            key=total_tune_diag["config_rmses"].__getitem__,
        )
        total_best_rmse = total_tune_diag["config_rmses"][total_best_cfg]
        total_best_spearman = total_tune_diag["config_spearman"][total_best_cfg]
        total_val_std = total_tune_diag["val_target_std"]
        print("\nSelf-tuning validation results:")
        print(f"  RMSE:                        {total_best_rmse:.4f}")
        print(f"  Val target point total std:  {total_val_std:.4f}")
        print(f"  Spearman rank correlation:   {total_best_spearman:.4f}")

    # ------------------------------------------------------------------
    # PointTotalModel sanity checks
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  PointTotalModel — Sanity Checks")
    print(f"{'=' * 60}\n")

    total_team_feats = total_model.get_season_team_features()

    _check(
        "Total: team features non-empty",
        not total_team_feats.empty,
        f"{len(total_team_feats)} teams",
    )

    # Symmetry: predict(A,B) ≈ predict(B,A) for point totals.
    total_men_teams = total_team_feats[
        total_team_feats["team_conf"].str.startswith("M_")
    ]["TeamID"].tolist()
    if len(total_men_teams) >= 2:
        t_a, t_b = total_men_teams[0], total_men_teams[1]
        total_pred_ab = total_model.predict_matchup(t_a, t_b)
        total_pred_ba = total_model.predict_matchup(t_b, t_a)
        total_ab = total_pred_ab["tree_pred_point_total"]
        total_ba = total_pred_ba["tree_pred_point_total"]
        total_sym_error = abs(total_ab - total_ba)
        _check(
            "Total symmetry: pred(A,B) ≈ pred(B,A)",
            total_sym_error < 5.0,
            f"total_ab={total_ab:.2f}  total_ba={total_ba:.2f}  "
            f"error={total_sym_error:.2f}",
        )
        _check(
            "Total internal reverse consistent",
            abs(total_pred_ab["tree_pred_point_total_reverse"] - total_ba) < 1e-4,
        )

    # Predictions should be positive and in a reasonable range (50-250).
    if len(total_men_teams) >= 2:
        t_a, t_b = total_men_teams[0], total_men_teams[1]
        pred = total_model.predict_matchup(t_a, t_b)
        total_val = pred["tree_pred_point_total"]
        _check(
            "Total prediction in reasonable range [50, 250]",
            50.0 <= total_val <= 250.0,
            f"predicted total={total_val:.2f}",
        )

    # No NaN predictions (spot-check).
    total_sample = (
        total_men_teams[:25] if len(total_men_teams) >= 25 else total_men_teams
    )
    total_nan_preds = 0
    for i in range(len(total_sample) - 1):
        result = total_model.predict_matchup(total_sample[i], total_sample[i + 1])
        if np.isnan(result["tree_pred_point_total"]):
            total_nan_preds += 1
    _check(
        f"Total: no NaN predictions (checked {len(total_sample) - 1} pairs)",
        total_nan_preds == 0,
        f"{total_nan_preds} NaN predictions" if total_nan_preds else "",
    )

    # Validation RMSE checks.
    if total_tune_diag and total_tune_diag["config_rmses"]:
        total_best_rmse = min(total_tune_diag["config_rmses"].values())
        _check(
            "Total: self-tuning validation RMSE <= 20",
            total_best_rmse <= 20.0,
            f"RMSE={total_best_rmse:.4f}",
        )
        total_best_spearman = total_tune_diag["config_spearman"][total_best_cfg]
        _check(
            "Total: self-tuning validation Spearman > 0.1",
            total_best_spearman > 0.1,
            f"Spearman={total_best_spearman:.4f}",
        )
        total_val_std = total_tune_diag["val_target_std"]
        _check(
            "Total: validation target std reasonable",
            total_val_std > 0.0,
            f"Target std={total_val_std:.4f}",
        )

    # Verify PointTotalModel on additional seasons.
    for extra_season in [2022, 2019]:
        try:
            extra_total = PointTotalModel(n_random_configs=8)
            extra_total.fit_season(season=extra_season, data=loader)
            extra_total_feats = extra_total.get_season_team_features()
            extra_total_diag = extra_total.get_last_tune_diagnostics()
            if extra_total_diag and extra_total_diag["config_rmses"]:
                et_best_cfg = min(
                    extra_total_diag["config_rmses"],
                    key=extra_total_diag["config_rmses"].__getitem__,
                )
                et_rmse = extra_total_diag["config_rmses"][et_best_cfg]
                et_spearman = extra_total_diag["config_spearman"][et_best_cfg]
                et_val_std = extra_total_diag["val_target_std"]
                detail = (
                    f"{len(extra_total_feats)} teams, val RMSE={et_rmse:.4f}, "
                    f"val std={et_val_std:.4f}, spearman={et_spearman:.4f}"
                )
            else:
                detail = f"{len(extra_total_feats)} teams, no tuning diagnostics"
            _check(
                f"PointTotalModel fit_season succeeds for season={extra_season}",
                not extra_total_feats.empty,
                detail,
            )
        except Exception as exc:  # noqa: BLE001
            _check(
                f"PointTotalModel fit_season succeeds for season={extra_season}",
                False,
                str(exc),
            )

    # ==================================================================
    # Cross-Season Diagnostics (both models on 2021-2023)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  Cross-Season Diagnostic — PointDiffModel (2021-2023)")
    print(f"{'=' * 60}\n")

    diag_diff_model = PointDiffModel()
    cross_diag_diff = diag_diff_model.tune_and_train(
        seasons=[2021, 2022, 2023],
        data=loader,
        n_random_configs=8,
    )
    print(f"  Median RMSE:       {cross_diag_diff['median_rmse']:.4f}")
    print(f"  Median Spearman:   {cross_diag_diff['median_spearman']:.4f}")
    print(f"  Best config:       {cross_diag_diff['best_config']}")
    print(f"  Median iterations: {cross_diag_diff['median_iterations']}")
    for sd in cross_diag_diff["season_diagnostics"]:
        print(f"    Season {sd['season']}: val target std={sd['val_target_std']:.4f}")

    print(f"\n{'=' * 60}")
    print("  Cross-Season Diagnostic — PointTotalModel (2021-2023)")
    print(f"{'=' * 60}\n")

    diag_total_model = PointTotalModel()
    cross_diag_total = diag_total_model.tune_and_train(
        seasons=[2021, 2022, 2023],
        data=loader,
        n_random_configs=8,
    )
    print(f"  Median RMSE:       {cross_diag_total['median_rmse']:.4f}")
    print(f"  Median Spearman:   {cross_diag_total['median_spearman']:.4f}")
    print(f"  Best config:       {cross_diag_total['best_config']}")
    print(f"  Median iterations: {cross_diag_total['median_iterations']}")
    for sd in cross_diag_total["season_diagnostics"]:
        print(f"    Season {sd['season']}: val target std={sd['val_target_std']:.4f}")

    # ==================================================================
    # Summary
    # ==================================================================
    passed, failed = counts
    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}\n")

    sys.exit(0 if failed == 0 else 1)
