"""
tree_ensembles.py — Stage 1 CatBoost point differential model for March Madness 2026.

This module provides:
  - FeatureBuilder: constructs per-team average box-score features from detailed
    regular-season results within a given DayNum window (current season only).
  - PointDiffModel: wraps CatBoost, handles within-season train/val splitting,
    per-season hyperparameter tuning, full-season retraining, and matchup
    prediction for Stage 2 feature generation.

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
    from src.models.tree_ensembles import PointDiffModel
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    model = PointDiffModel()
    model.fit_season(season=2024, data=loader)  # auto-tunes then retrains
    result = model.predict_matchup(team_a=1234, team_b=1345)

Optional cross-season diagnostic:
    diag = model.tune_and_train(seasons=[2021, 2022, 2023], data=loader)
    # Inspect how hyperparameters vary across seasons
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

        All focal team features are prefixed with ``A_`` and all opponent team
        features with ``B_`` to avoid namespace collisions between a team's
        offensive stats and its defensive stats (which use ``opp_`` naming
        at the per-team level).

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
            ``ctx_gender``, and ``target_point_diff``.  Teams absent from
            *team_features* (insufficient games) are skipped.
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

            rows.append(self._make_row(w_feats, l_feats, point_diff, gender_val))
            rows.append(self._make_row(l_feats, w_feats, -point_diff, gender_val))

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
        """Merge conference abbreviation onto the stats DataFrame.

        Conference abbreviations are prefixed with the gender indicator
        (e.g., 'M_ACC') to avoid collisions between men's and women's
        conferences that happen to share an abbreviation.
        """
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
        point_diff: int,
        gender_val: int,
    ) -> dict:
        """Build a single training row from focal and opponent feature Series.

        All focal team features are prefixed with ``A_`` and all opponent
        team features with ``B_``.  This avoids the namespace collision where
        a focal team's ``opp_*`` columns (defensive stats — points allowed,
        opponent FG%, etc.) would collide with the opponent's ``team_*``
        columns remapped to ``opp_*``.

        The resulting columns are e.g.:
          - A_team_pts_per_game: focal team's points scored per game
          - A_opp_pts_per_game: focal team's points allowed per game
          - B_team_pts_per_game: opponent's points scored per game
          - B_opp_pts_per_game: opponent's points allowed per game
          - A_team_conf: focal team's conference
          - B_team_conf: opponent's conference
          - ctx_gender: 0=men, 1=women
        """
        row: dict = {}

        # Focal team: all columns with A_ prefix.
        for col in focal.index:
            if col == "TeamID":
                continue
            row[f"A_{col}"] = focal[col]

        # Opponent team: all columns with B_ prefix.
        for col in opp.index:
            if col == "TeamID":
                continue
            row[f"B_{col}"] = opp[col]

        row["ctx_gender"] = gender_val
        row["target_point_diff"] = point_diff

        return row


# ---------------------------------------------------------------------------
# PointDiffModel
# ---------------------------------------------------------------------------


class PointDiffModel:
    """CatBoost point differential model — one instance per season.

    This model is trained per season on regular-season detailed results.
    Its predictions for hypothetical matchups serve as Stage 2 features.

    ELO ratings are intentionally excluded (see module docstring for rationale).

    Default workflow: call ``fit_season(season, data)`` without params to
    run the full per-season pipeline (tune hyperparameters on 60/40 split,
    then retrain on full data with median-optimal parameters).

    Alternatively, call ``tune_and_train(seasons, data)`` for cross-season
    diagnostic exploration, then pass the resulting params to ``fit_season``.

    Parameters
    ----------
    catboost_params:
        Override default CatBoost parameters.  Keys are any CatBoostRegressor
        constructor parameters.  If ``None``, defaults are used.
    min_games:
        Minimum games in the feature window for a team to be included.
    n_random_configs:
        Number of random hyperparameter configurations to evaluate during
        per-season self-tuning.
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
    }

    # Hyperparameter grid for tuning.
    _PARAM_GRID: dict[str, list] = {
        "learning_rate": [0.01, 0.05, 0.1],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bylevel": [0.7, 0.8, 1.0],
    }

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
        self._season_features: pd.DataFrame | None = None  # full-season team features
        self._season: int | None = None
        self._cat_feature_names: list[str] = [
            "A_team_conf",
            "B_team_conf",
            "ctx_gender",
        ]
        # Diagnostics from the most recent tuning run (per-season or cross-season).
        self._last_tune_diagnostics: dict | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build_features(
        self,
        season: int,
        gender: str,
        detailed_games: pd.DataFrame,
        team_conferences: pd.DataFrame,
        day_num_cutoff: int | None = None,
    ) -> pd.DataFrame:
        """Compute per-team average stats from games up to *day_num_cutoff*.

        Parameters
        ----------
        season:
            Used only for logging.
        gender:
            ``'M'`` or ``'W'``.
        detailed_games:
            Detailed regular-season results for this season.
        team_conferences:
            Team-to-conference mapping for this season.
        day_num_cutoff:
            Inclusive DayNum cutoff.  ``None`` -> all games.

        Returns
        -------
        pd.DataFrame
            One row per qualifying team: ``TeamID``, ``team_conf``, and all
            feature columns.
        """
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
        """Build game-level rows with team features and point diff target.

        Features are computed from games with DayNum <= *feature_cutoff_day*.
        Target rows come from *target_games* (may overlap or differ from the
        feature window — see module docstring for the intentional mild leakage).

        Parameters
        ----------
        season:
            Season identifier (for logging).
        gender:
            ``'M'`` or ``'W'``.
        detailed_games:
            Full season detailed games (all DayNums).
        team_conferences:
            Team-to-conference mapping for this season.
        feature_cutoff_day:
            DayNum cutoff for feature computation.
        target_games:
            Games whose point differentials are the prediction targets.

        Returns
        -------
        pd.DataFrame
            Two rows per game (one per team perspective) with feature and
            target columns.
        """
        team_features = self.build_features(
            season=season,
            gender=gender,
            detailed_games=detailed_games,
            team_conferences=team_conferences,
            day_num_cutoff=feature_cutoff_day,
        )
        if team_features.empty:
            return pd.DataFrame()

        return self._builder.build_game_rows(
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

        This is an **optional** cross-season diagnostic utility.  The default
        workflow is ``fit_season(season, data)`` which self-tunes per season.

        For each season and each hyperparameter configuration:
        1. Compute team features from the first 60% of the season (by DayNum).
        2. Evaluate validation RMSE on the remaining 40% of games.
        3. Track the best configuration per season and across seasons.

        Parameters
        ----------
        seasons:
            List of seasons to tune on (typically 3-5 seasons).
        data:
            Loaded and validated ``MarchMadnessData`` instance.
        n_random_configs:
            Number of random hyperparameter configurations to try.
            Defaults to ``self._n_random_configs``.
        random_seed:
            Seed for the random configuration sampler.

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
        config_sign_acc: dict[int, list[float]] = {i: [] for i in range(len(configs))}

        for season in seasons:
            diag = self._tune_single_season(season, data, configs)
            season_diagnostics.append(diag)
            for cfg_idx, rmse in diag["config_rmses"].items():
                config_rmses[cfg_idx].append(rmse)
            for cfg_idx, rho in diag["config_spearman"].items():
                config_spearman[cfg_idx].append(rho)
            for cfg_idx, acc in diag["config_sign_acc"].items():
                config_sign_acc[cfg_idx].append(acc)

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
            "early_stopping_rounds": None,  # fixed iteration count for retraining
        }

        best_median_spearman = (
            float(np.median(config_spearman[best_cfg_idx]))
            if config_spearman[best_cfg_idx]
            else float("nan")
        )
        best_median_sign_acc = (
            float(np.median(config_sign_acc[best_cfg_idx]))
            if config_sign_acc[best_cfg_idx]
            else float("nan")
        )

        logger.info(
            "Cross-season tuning complete. Best config: %s  Median RMSE: %.4f  "
            "Median Spearman: %.4f  Median sign acc: %.4f  Median iterations: %d",
            best_config,
            median_rmses[best_cfg_idx],
            best_median_spearman,
            best_median_sign_acc,
            median_iterations,
        )

        return {
            "best_params": best_params,
            "best_config": best_config,
            "median_rmse": median_rmses[best_cfg_idx],
            "median_spearman": best_median_spearman,
            "median_sign_acc": best_median_sign_acc,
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

        If *params* is provided (e.g., from a prior ``tune_and_train`` call),
        those parameters are used directly for retraining on full data.

        After calling this method, ``predict_matchup`` and
        ``get_season_team_features`` are available for the fitted season.

        Parameters
        ----------
        season:
            Target season.
        data:
            Loaded and validated ``MarchMadnessData`` instance.
        params:
            Optional hyperparameters. If ``None``, per-season self-tuning
            is performed.
        """
        d = data.march_madness_data
        if d is None:
            raise RuntimeError("Data not loaded.")

        # Step 1: determine hyperparameters.
        if params is None:
            params = self._self_tune_season(season, data)

        # Step 2: build full-season features and training rows.
        rows_list: list[pd.DataFrame] = []
        full_features_list: list[pd.DataFrame] = []

        for gender in ("M", "W"):
            detailed = self._get_detailed_season(gender, season, data)
            if detailed is None:
                continue

            conf_df = self._get_season_conferences(gender, season, data)
            reg_games = detailed[detailed["DayNum"] <= 132]

            # Full-season features for matchup prediction.
            full_feats = self.build_features(
                season=season,
                gender=gender,
                detailed_games=reg_games,
                team_conferences=conf_df,
                day_num_cutoff=None,
            )
            if not full_feats.empty:
                full_features_list.append(full_feats)

            # Training rows: all regular-season games with full-season features.
            game_rows = self._builder.build_game_rows(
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

        # Step 3: fit CatBoost on full data.
        feature_cols, cat_indices = self._get_feature_cols_and_cat_indices(train_df)
        X = train_df[feature_cols]
        y = train_df["target_point_diff"].astype(float)

        fit_params = {k: v for k, v in params.items() if v is not None}
        fit_params.setdefault("verbose", 0)

        self._model = CatBoostRegressor(**fit_params)
        train_pool = Pool(X, y, cat_features=cat_indices)
        self._model.fit(train_pool)

        logger.info(
            "fit_season: season=%d, training rows=%d, features=%d, iterations=%s.",
            season,
            len(train_df),
            len(feature_cols),
            self._model.tree_count_,
        )

    def predict_matchup(self, team_a: int, team_b: int) -> dict:
        """Predict point differential for a hypothetical matchup.

        Parameters
        ----------
        team_a:
            Focal team ID.
        team_b:
            Opponent team ID.

        Returns
        -------
        dict with keys:
            - ``tree_pred_point_diff``: predicted point diff (A score - B score)
            - ``tree_pred_point_diff_abs``: absolute value (magnitude of gap)
            - ``tree_pred_point_diff_reverse``: predicted diff from B's perspective
              (should be approximately negative of forward prediction)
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

        row_ab = self._builder._make_row(a_feats, b_feats, 0, gender_val)
        row_ba = self._builder._make_row(b_feats, a_feats, 0, gender_val)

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
    # Private helpers
    # ------------------------------------------------------------------

    def _self_tune_season(self, season: int, data: MarchMadnessData) -> dict:
        """Tune hyperparameters within a single season's 60/40 split.

        Evaluates ``n_random_configs`` configurations, selects the top
        performers (top 25% or top 3, whichever is larger), and returns
        median-optimal hyperparameters from that elite set.
        """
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

        # Select top configs by validation RMSE.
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

        # Compute median hyperparameters from the top configs.
        median_params: dict = {}
        for param_name in self._PARAM_GRID:
            values = [configs[idx][param_name] for idx in top_indices]
            if isinstance(values[0], float):
                median_params[param_name] = float(np.median(values))
            else:
                median_params[param_name] = int(np.median(values))

        # Median optimal iteration count from top configs.
        top_iterations = [
            diag["config_best_iterations"].get(idx, _MAX_ITERATIONS)
            for idx in top_indices
        ]
        median_iterations = int(np.median(top_iterations))

        best_params = {
            **self._DEFAULT_PARAMS,
            **median_params,
            "iterations": median_iterations,
            "early_stopping_rounds": None,  # fixed count for full retrain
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
        """Run all configs on one season; return per-config RMSE and best iterations."""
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
        y_train = train_df["target_point_diff"].astype(float)
        X_val = val_df[feature_cols]
        y_val = val_df["target_point_diff"].astype(float)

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
            "Season=%d tuning done. Best config idx=%d RMSE=%.4f spearman=%.4f "
            "sign_acc=%.4f iter=%d (train rows=%d val rows=%d, val target std=%.2f).",
            season,
            best_cfg,
            config_rmses[best_cfg],
            config_spearman[best_cfg],
            config_sign_acc[best_cfg],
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

            # Determine the 60th-percentile DayNum from actual game data.
            cutoff = int(reg_games["DayNum"].quantile(_FEATURE_CUTOFF_QUANTILE))

            train_games = reg_games[reg_games["DayNum"] <= cutoff]
            val_games = reg_games[reg_games["DayNum"] > cutoff]

            if train_games.empty or val_games.empty:
                continue

            # Features from the training window only.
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
        exclude = {"target_point_diff", "TeamID", "opp_TeamID"}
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

    # ==================================================================
    # Primary demo: per-season self-tuning pipeline (default workflow)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  PointDiffModel — Per-Season Self-Tuning (2024)")
    print(f"{'=' * 60}\n")

    model = PointDiffModel(n_random_configs=12)
    model.fit_season(season=2024, data=loader)  # auto-tunes then retrains

    print("\nFeature importances (top 20):")
    importances = model.get_feature_importances()
    print(importances.head(20).to_string(index=False))

    tune_diag = model.get_last_tune_diagnostics()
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
    # Sanity checks
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  Sanity Checks")
    print(f"{'=' * 60}\n")

    counts = [0, 0]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        counts[0 if condition else 1] += 1

    team_feats = model.get_season_team_features()

    # 1. Non-empty feature set.
    _check("Team features non-empty", not team_feats.empty, f"{len(team_feats)} teams")

    # 2. No NaN in numeric feature columns.
    numeric_cols = team_feats.select_dtypes(include=[np.number]).columns.tolist()
    nan_counts = team_feats[numeric_cols].isna().sum()
    high_nan = nan_counts[nan_counts > len(team_feats) * 0.05]
    _check(
        "No high-NaN feature columns (>5% missing)",
        len(high_nan) == 0,
        f"problem cols: {high_nan.to_dict()}" if len(high_nan) else "",
    )

    # 3. A_/B_ prefix convention: verify no namespace collisions in game rows.
    # Build a sample game row and check that A_ and B_ columns don't overlap.
    men_teams = team_feats[team_feats["team_conf"].str.startswith("M_")][
        "TeamID"
    ].tolist()
    if len(men_teams) >= 2:
        feat_idx = team_feats.set_index("TeamID")
        sample_row = FeatureBuilder._make_row(
            feat_idx.loc[men_teams[0]], feat_idx.loc[men_teams[1]], 5, 0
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
        # Verify no unprefixed feature columns remain (except ctx_gender, target).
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

    # 4. Symmetry: predict(A,B) ≈ -predict(B,A).
    if len(men_teams) >= 2:
        t_a, t_b = men_teams[0], men_teams[1]
        pred_ab = model.predict_matchup(t_a, t_b)
        pred_ba = model.predict_matchup(t_b, t_a)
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

    # 5. No NaN predictions for any valid team pair (spot-check 50 pairs).
    sample_teams = men_teams[:25] if len(men_teams) >= 25 else men_teams
    nan_preds = 0
    for i in range(len(sample_teams) - 1):
        result = model.predict_matchup(sample_teams[i], sample_teams[i + 1])
        if np.isnan(result["tree_pred_point_diff"]):
            nan_preds += 1
    _check(
        f"No NaN predictions (checked {len(sample_teams) - 1} pairs)",
        nan_preds == 0,
        f"{nan_preds} NaN predictions" if nan_preds else "",
    )

    # 6. Validation RMSE from self-tuning diagnostics — should be <= 15.
    if tune_diag and tune_diag["config_rmses"]:
        best_rmse = min(tune_diag["config_rmses"].values())
        _check(
            "Self-tuning validation RMSE <= 15",
            best_rmse <= 15.0,
            f"RMSE={best_rmse:.4f}",
        )
        # Also check that Spearman correlation, sign accuracy, and target std are reasonable.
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

    # 7. Verify self-tuning pipeline on additional seasons.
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
                f"Self-tuning fit_season succeeds for season={extra_season}",
                not extra_feats.empty,
                detail,
            )
        except Exception as exc:  # noqa: BLE001
            _check(
                f"Self-tuning fit_season succeeds for season={extra_season}",
                False,
                str(exc),
            )

    # ==================================================================
    # Secondary demo: cross-season diagnostic (optional workflow)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print("  Cross-Season Diagnostic (tune_and_train on 2021-2023)")
    print(f"{'=' * 60}\n")

    diag_model = PointDiffModel()
    cross_diag = diag_model.tune_and_train(
        seasons=[2021, 2022, 2023],
        data=loader,
        n_random_configs=8,
    )
    print(f"  Cross-season median RMSE:       {cross_diag['median_rmse']:.4f}")
    print(f"  Cross-season median spearman:  {cross_diag['median_spearman']:.4f}")
    print(f"  Cross-season median sign acc:  {cross_diag['median_sign_acc']:.4f}")
    print(f"  Best config: {cross_diag['best_config']}")
    print(f"  Median iterations: {cross_diag['median_iterations']}")
    for sd in cross_diag["season_diagnostics"]:
        print(f"    Season {sd['season']}: val target std={sd['val_target_std']:.4f}")

    passed, failed = counts
    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}\n")

    sys.exit(0 if failed == 0 else 1)
