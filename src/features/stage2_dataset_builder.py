"""
stage2_dataset_builder.py — Constructs the Stage 2 tournament prediction dataset.

Orchestrates all Stage 1 models and feature modules to produce a single tabular
dataset of historical tournament games (one row per game) annotated with pre-game
features.  The dataset is saved as parquet for efficient loading during Stage 2
model development.

Each row is oriented canonically: TeamA = lower TeamID, TeamB = higher TeamID,
matching the submission format ``{Season}_{LowerID}_{HigherID}``.

See ``stage2_strategy.txt`` for full design rationale and feature specification.

Usage:
    from src.features.stage2_dataset_builder import Stage2DatasetBuilder
    from src.data_loading import MarchMadnessData

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    builder = Stage2DatasetBuilder(data=loader)
    df = builder.build_dataset()
    builder.save(df, "data/stage2_dataset.parquet")
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

from src.features.conference_features import compute_conference_features
from src.features.elo import compute_season_elo
from src.features.massey import compute_massey_aggregates
from src.features.season_summary import compute_season_summary
from src.models.collaborative_filtering import train_collaborative_filtering
from src.models.neural_collaborative_filtering import (
    train_neural_collaborative_filtering,
)
from src.models.neural_collaborative_filtering_point_differential import (
    train_neural_cf_point_differential,
)
from src.models.tree_ensembles import PointDiffModel, PointTotalModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum season for detailed box-score data by gender.
_DETAILED_MIN_SEASON: dict[str, int] = {"M": 2003, "W": 2010}

# Massey ordinals are men-only and start in 2003.
_MASSEY_MIN_SEASON: int = 2003

# Curated tree per-team feature columns to include in Stage 2.
_TREE_CURATED_FEATURES: list[str] = [
    "team_net_rating",
    "team_off_rating",
    "team_def_rating",
    "team_efg_pct",
    "team_off_tov_pct",
    "team_off_orb_pct",
    "team_possessions_per_game",
]

# Conference features to include as A_/B_ per-team columns.
_CONF_PER_TEAM_FEATURES: list[str] = [
    "close_game_win_rate",
    "close_game_count",
    "reg_season_margin_avg",
    "conf_tourney_games_played",
    "conf_tourney_win_rate",
    "conf_tourney_margin_avg",
    "won_conf_tourney",
    "conf_tourney_placement",
    "conf_standing_rank",
    "conf_tourney_overperformance",
]

# Conference difference features.
_CONF_DIFF_FEATURES: list[str] = [
    "close_game_win_rate",
    "reg_season_margin_avg",
    "conf_tourney_margin_avg",
    "conf_standing_rank",
    "conf_tourney_overperformance",
]

# Season summary features to include as A_/B_ columns.
_SUMMARY_PER_TEAM_FEATURES: list[str] = [
    "win_rate",
    "pts_per_game",
    "opp_pts_per_game",
    "margin_avg",
    "score_std",
    "games_played",
    "pythagorean_wp",
    "sos_win_rate",
]

# Season summary difference features.
_SUMMARY_DIFF_FEATURES: list[str] = [
    "win_rate",
    "pts_per_game",
    "margin_avg",
    "pythagorean_wp",
    "sos_win_rate",
]

# Massey features to include as A_/B_ columns.
_MASSEY_PER_TEAM_FEATURES: list[str] = [
    "massey_median_rank",
    "massey_mean_rank",
    "massey_std_rank",
    "massey_n_systems",
]

# Massey difference features.
_MASSEY_DIFF_FEATURES: list[str] = [
    "massey_median_rank",
    "massey_mean_rank",
]


# ---------------------------------------------------------------------------
# Stage2DatasetBuilder
# ---------------------------------------------------------------------------


class Stage2DatasetBuilder:
    """Orchestrates construction of the Stage 2 tournament prediction dataset.

    Parameters
    ----------
    data:
        Loaded and validated MarchMadnessData instance.
    device:
        PyTorch device for Stage 1 model training (default 'cpu').
    """

    def __init__(self, data: MarchMadnessData, device: str = "cpu") -> None:
        self._data = data
        self._device = device

    def build_dataset(
        self,
        genders: list[str] | None = None,
        seasons: list[int] | None = None,
    ) -> pd.DataFrame:
        """Build the full Stage 2 dataset from historical tournament games.

        Parameters
        ----------
        genders:
            Genders to process. Defaults to ['M', 'W'].
        seasons:
            If provided, restrict to these seasons. Otherwise uses all
            available tournament seasons (excluding 2020 which has no games).

        Returns
        -------
        pd.DataFrame
            One row per tournament game with all features. See
            ``stage2_strategy.txt`` for the complete field specification.
        """
        if genders is None:
            genders = ["M", "W"]

        all_rows: list[dict] = []
        total_start = time.time()

        for gender in genders:
            tourney_all = self._data.get_tourney_games(gender, detailed=False)
            available_seasons = sorted(tourney_all["Season"].unique())

            if seasons is not None:
                available_seasons = [s for s in available_seasons if s in seasons]

            logger.info(
                "Building Stage 2 dataset: gender=%s, %d seasons.",
                gender,
                len(available_seasons),
            )

            for season in available_seasons:
                season_start = time.time()
                season_tourney = tourney_all[tourney_all["Season"] == season]

                if season_tourney.empty:
                    continue

                try:
                    rows = self._build_season(
                        gender=gender,
                        season=season,
                        tourney_games=season_tourney,
                    )
                    all_rows.extend(rows)
                    elapsed = time.time() - season_start
                    logger.info(
                        "  %s/%d: %d games → %d rows (%.1fs)",
                        gender,
                        season,
                        len(season_tourney),
                        len(rows),
                        elapsed,
                    )
                except Exception:
                    logger.exception(
                        "  %s/%d: FAILED — skipping season.", gender, season
                    )

        df = pd.DataFrame(all_rows)
        total_elapsed = time.time() - total_start
        logger.info(
            "Stage 2 dataset complete: %d rows, %d columns (%.1fs total).",
            len(df),
            len(df.columns),
            total_elapsed,
        )

        return df

    def save(self, df: pd.DataFrame, path: str | Path) -> None:
        """Save dataset to parquet."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        logger.info("Saved Stage 2 dataset to %s (%d rows).", path, len(df))

    # ------------------------------------------------------------------
    # Per-season pipeline
    # ------------------------------------------------------------------

    def _build_season(
        self,
        gender: str,
        season: int,
        tourney_games: pd.DataFrame,
    ) -> list[dict]:
        """Build rows for one (gender, season)."""

        # 1. Train Stage 1 models
        cf_result = train_collaborative_filtering(
            gender=gender, season=season, data=self._data, device=self._device
        )
        ncf_result = train_neural_collaborative_filtering(
            gender=gender, season=season, data=self._data, device=self._device
        )
        ncf_pd_result = train_neural_cf_point_differential(
            gender=gender, season=season, data=self._data, device=self._device
        )
        _elo_calc, elo_terminal = compute_season_elo(
            season=season, gender=gender, data=self._data
        )

        # 2. Tree ensembles (conditional on detailed box scores)
        has_detailed = season >= _DETAILED_MIN_SEASON.get(gender, 9999)
        diff_model: PointDiffModel | None = None
        total_model: PointTotalModel | None = None
        tree_team_feats: pd.DataFrame | None = None

        if has_detailed:
            try:
                diff_model = PointDiffModel()
                diff_model.fit_season(season=season, data=self._data)
                total_model = PointTotalModel()
                total_model.fit_season(season=season, data=self._data)
                tree_team_feats = diff_model.get_season_team_features()
            except Exception:
                logger.warning(
                    "  %s/%d: tree ensemble training failed; proceeding without.",
                    gender,
                    season,
                )
                diff_model = None
                total_model = None
                tree_team_feats = None

        # 3. Contextual features
        conf_feats = compute_conference_features(
            season=season, gender=gender, data=self._data
        )
        compact_feats = compute_season_summary(
            season=season, gender=gender, data=self._data
        )
        massey_feats = compute_massey_aggregates(
            season=season, gender=gender, data=self._data
        )

        # 4. Seeds
        seeds_df = self._data.get_seeds_with_numeric(gender)
        season_seeds = seeds_df[seeds_df["Season"] == season]

        # Index feature DataFrames for fast lookups
        elo_idx = elo_terminal.set_index("TeamID")
        conf_idx = conf_feats.set_index("TeamID") if not conf_feats.empty else None
        compact_idx = (
            compact_feats.set_index("TeamID") if not compact_feats.empty else None
        )
        massey_idx = (
            massey_feats.set_index("TeamID") if not massey_feats.empty else None
        )
        seed_idx = season_seeds.set_index("TeamID") if not season_seeds.empty else None
        tree_feat_idx = (
            tree_team_feats.set_index("TeamID")
            if tree_team_feats is not None and not tree_team_feats.empty
            else None
        )

        # 5. Tournament round mapping
        d = self._data.march_madness_data
        seed_round_slots = d.m_seed_round_slots if d is not None else None
        round_mapping = _build_round_mapping(gender, tourney_games, seed_round_slots)

        # 6. Build rows
        rows: list[dict] = []
        for game in tourney_games.itertuples(index=False):
            w_team = int(game.WTeamID)
            l_team = int(game.LTeamID)
            team_a = min(w_team, l_team)
            team_b = max(w_team, l_team)
            target = 1 if w_team == team_a else 0

            row: dict = {
                "Season": season,
                "DayNum": int(game.DayNum),
                "TeamA": team_a,
                "TeamB": team_b,
                "target_a_wins": target,
                "ctx_gender": 0 if gender == "M" else 1,
                "tournament_round": round_mapping.get(int(game.DayNum), -1),
            }

            # CF features
            try:
                row.update(cf_result.get_prediction_features(team_a, team_b))
            except (KeyError, ValueError):
                row.update(
                    {"cf_prob_a_wins": np.nan, "cf_prob_b_wins": np.nan,
                     "cf_logit_diff": np.nan}
                )

            # NCF features
            try:
                row.update(ncf_result.get_prediction_features(team_a, team_b))
            except (KeyError, ValueError):
                row.update(
                    {"ncf_prob_a_wins": np.nan, "ncf_prob_b_wins": np.nan,
                     "ncf_logit_diff": np.nan}
                )

            # NCF point-differential features
            try:
                row.update(ncf_pd_result.get_prediction_features(team_a, team_b))
            except (KeyError, ValueError):
                row.update(
                    {"ncf_pd_predicted_diff": np.nan,
                     "ncf_pd_predicted_diff_reverse": np.nan,
                     "ncf_pd_predicted_diff_avg": np.nan}
                )

            # ELO features
            _attach_elo_features(row, team_a, team_b, elo_idx)

            # Seed features
            _attach_seed_features(row, team_a, team_b, seed_idx)

            # Conference features
            _attach_per_team_features(
                row, team_a, team_b, conf_idx,
                _CONF_PER_TEAM_FEATURES, _CONF_DIFF_FEATURES, prefix="conf",
            )
            has_conf_tourney = (
                conf_idx is not None
                and "conf_tourney_games_played" in conf_idx.columns
                and conf_idx["conf_tourney_games_played"].notna().any()
            )
            row["has_conf_tourney_features"] = 1 if has_conf_tourney else 0

            # Season summary features
            _attach_per_team_features(
                row, team_a, team_b, compact_idx,
                _SUMMARY_PER_TEAM_FEATURES, _SUMMARY_DIFF_FEATURES, prefix="ss",
            )

            # Tree ensemble features
            if diff_model is not None and total_model is not None:
                try:
                    row.update(diff_model.predict_matchup(team_a, team_b))
                except (KeyError, ValueError):
                    row.update(
                        {"tree_pred_point_diff": np.nan,
                         "tree_pred_point_diff_abs": np.nan,
                         "tree_pred_point_diff_reverse": np.nan}
                    )
                try:
                    row.update(total_model.predict_matchup(team_a, team_b))
                except (KeyError, ValueError):
                    row.update(
                        {"tree_pred_point_total": np.nan,
                         "tree_pred_point_total_reverse": np.nan}
                    )
                _attach_tree_curated_features(row, team_a, team_b, tree_feat_idx)
                row["has_tree_features"] = 1
            else:
                _fill_tree_nans(row)
                row["has_tree_features"] = 0

            # Massey features
            _attach_per_team_features(
                row, team_a, team_b, massey_idx,
                _MASSEY_PER_TEAM_FEATURES, _MASSEY_DIFF_FEATURES, prefix="massey",
            )
            row["has_massey_features"] = (
                1 if massey_idx is not None and not massey_idx.empty else 0
            )

            rows.append(row)

        return rows


# ---------------------------------------------------------------------------
# Tournament round mapping
# ---------------------------------------------------------------------------


# Standard bracket game counts per round (cumulative thresholds).
# First Four (4), R64 (32), R32 (16), S16 (8), E8 (4), F4 (2), Championship (1).
_BRACKET_ROUND_SIZES: list[int] = [4, 32, 16, 8, 4, 2, 1]


def _build_round_mapping(
    gender: str,
    tourney_games: pd.DataFrame,
    seed_round_slots: pd.DataFrame | None,
) -> dict[int, int]:
    """Map each DayNum to a tournament round (0–6) for one season's games.

    For men: uses the official ``MNCAATourneySeedRoundSlots`` DayNum ranges.
    For women: uses a game-count heuristic based on bracket structure.

    Round encoding: 0=First Four, 1=R64, 2=R32, 3=Sweet16, 4=Elite8,
    5=Final Four, 6=Championship.
    """
    if gender == "M" and seed_round_slots is not None and not seed_round_slots.empty:
        mapping = _round_mapping_from_slots(seed_round_slots)
        # Fill gaps for DayNums not in the slot file (e.g. M/2021 COVID bubble).
        actual_days = set(int(d) for d in tourney_games["DayNum"].unique())
        unmapped = actual_days - set(mapping)
        if unmapped:
            sorted_known = sorted(mapping.keys())
            for d in unmapped:
                # Assign to the round of the nearest lower mapped DayNum.
                prev = [k for k in sorted_known if k < d]
                if prev:
                    mapping[d] = mapping[prev[-1]]
                else:
                    mapping[d] = mapping[sorted_known[0]]
        return mapping
    return _round_mapping_from_game_counts(tourney_games)


def _round_mapping_from_slots(seed_round_slots: pd.DataFrame) -> dict[int, int]:
    """Build DayNum→round mapping from MNCAATourneySeedRoundSlots."""
    mapping: dict[int, int] = {}
    for _, slot_row in seed_round_slots.iterrows():
        game_round = int(slot_row["GameRound"])
        early = int(slot_row["EarlyDayNum"])
        late = int(slot_row["LateDayNum"])
        for d in range(early, late + 1):
            if d not in mapping:
                mapping[d] = game_round
    return mapping


def _round_mapping_from_game_counts(tourney_games: pd.DataFrame) -> dict[int, int]:
    """Infer DayNum→round from game counts using bracket structure.

    Sort games by DayNum, count games per day, then assign rounds by
    matching cumulative counts against the standard bracket sizes.
    """
    day_counts = tourney_games.groupby("DayNum").size().sort_index()
    n_total = int(day_counts.sum())

    # Determine whether this bracket has a First Four (67+ games) or not.
    has_first_four = n_total >= 65
    if has_first_four:
        round_sizes = list(_BRACKET_ROUND_SIZES)
    else:
        # No First Four: skip round 0, start at R64.
        round_sizes = list(_BRACKET_ROUND_SIZES[1:])

    # Build cumulative thresholds for round boundaries.
    thresholds: list[int] = []
    cumsum = 0
    for size in round_sizes:
        cumsum += size
        thresholds.append(cumsum)

    # Round labels: if First Four present, rounds are 0-6; otherwise 1-6.
    round_start = 0 if has_first_four else 1

    mapping: dict[int, int] = {}
    cumulative = 0
    threshold_idx = 0
    for daynum, count in day_counts.items():
        cumulative += count
        # Advance past any thresholds we've passed.
        while threshold_idx < len(thresholds) - 1 and cumulative > thresholds[threshold_idx]:
            threshold_idx += 1
        mapping[int(daynum)] = round_start + threshold_idx

    return mapping


# ---------------------------------------------------------------------------
# Feature attachment helpers
# ---------------------------------------------------------------------------


def _attach_elo_features(
    row: dict, team_a: int, team_b: int, elo_idx: pd.DataFrame
) -> None:
    """Attach ELO terminal ratings and derived features."""
    for k in [15, 25, 35]:
        col = f"elo_k{k}"
        a_val = _safe_lookup(elo_idx, team_a, col)
        b_val = _safe_lookup(elo_idx, team_b, col)
        row[f"A_elo_k{k}"] = a_val
        row[f"B_elo_k{k}"] = b_val

        if a_val is not np.nan and b_val is not np.nan:
            diff = a_val - b_val
            row[f"elo_diff_k{k}"] = diff
            row[f"elo_win_prob_k{k}"] = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        else:
            row[f"elo_diff_k{k}"] = np.nan
            row[f"elo_win_prob_k{k}"] = np.nan


def _attach_seed_features(
    row: dict,
    team_a: int,
    team_b: int,
    seed_idx: pd.DataFrame | None,
) -> None:
    """Attach tournament seed features."""
    a_seed = _safe_lookup(seed_idx, team_a, "SeedNum") if seed_idx is not None else np.nan
    b_seed = _safe_lookup(seed_idx, team_b, "SeedNum") if seed_idx is not None else np.nan
    # SeedRegion is a string column — use _safe_lookup_str to avoid float coercion
    a_region = _safe_lookup_str(seed_idx, team_a, "SeedRegion") if seed_idx is not None else None
    b_region = _safe_lookup_str(seed_idx, team_b, "SeedRegion") if seed_idx is not None else None

    row["A_seed"] = a_seed
    row["B_seed"] = b_seed

    if not _is_nan(a_seed) and not _is_nan(b_seed):
        row["seed_diff"] = a_seed - b_seed
        row["seed_sum"] = a_seed + b_seed
    else:
        row["seed_diff"] = np.nan
        row["seed_sum"] = np.nan

    row["same_region"] = (
        1 if (a_region is not None and b_region is not None and a_region == b_region)
        else 0
    )


def _attach_per_team_features(
    row: dict,
    team_a: int,
    team_b: int,
    feat_idx: pd.DataFrame | None,
    per_team_cols: list[str],
    diff_cols: list[str],
    prefix: str,
) -> None:
    """Attach per-team features with A_/B_ prefixes and difference columns."""
    for col in per_team_cols:
        a_val = _safe_lookup(feat_idx, team_a, col) if feat_idx is not None else np.nan
        b_val = _safe_lookup(feat_idx, team_b, col) if feat_idx is not None else np.nan
        row[f"A_{prefix}_{col}"] = a_val
        row[f"B_{prefix}_{col}"] = b_val

    for col in diff_cols:
        a_key = f"A_{prefix}_{col}"
        b_key = f"B_{prefix}_{col}"
        a_val = row.get(a_key, np.nan)
        b_val = row.get(b_key, np.nan)
        if not _is_nan(a_val) and not _is_nan(b_val):
            row[f"diff_{prefix}_{col}"] = a_val - b_val
        else:
            row[f"diff_{prefix}_{col}"] = np.nan


def _attach_tree_curated_features(
    row: dict,
    team_a: int,
    team_b: int,
    tree_feat_idx: pd.DataFrame | None,
) -> None:
    """Attach curated subset of tree ensemble per-team features."""
    for col in _TREE_CURATED_FEATURES:
        a_val = _safe_lookup(tree_feat_idx, team_a, col) if tree_feat_idx is not None else np.nan
        b_val = _safe_lookup(tree_feat_idx, team_b, col) if tree_feat_idx is not None else np.nan
        row[f"A_tree_{col}"] = a_val
        row[f"B_tree_{col}"] = b_val

        if not _is_nan(a_val) and not _is_nan(b_val):
            row[f"diff_tree_{col}"] = a_val - b_val
        else:
            row[f"diff_tree_{col}"] = np.nan

    # Matchup interactions: A's offense vs B's defense and vice versa
    a_off = row.get("A_tree_team_off_rating", np.nan)
    b_def = row.get("B_tree_team_def_rating", np.nan)
    b_off = row.get("B_tree_team_off_rating", np.nan)
    a_def = row.get("A_tree_team_def_rating", np.nan)

    row["matchup_off_vs_def_a"] = (
        a_off - b_def if not _is_nan(a_off) and not _is_nan(b_def) else np.nan
    )
    row["matchup_off_vs_def_b"] = (
        b_off - a_def if not _is_nan(b_off) and not _is_nan(a_def) else np.nan
    )


def _fill_tree_nans(row: dict) -> None:
    """Fill all tree-related feature columns with NaN."""
    row["tree_pred_point_diff"] = np.nan
    row["tree_pred_point_diff_abs"] = np.nan
    row["tree_pred_point_diff_reverse"] = np.nan
    row["tree_pred_point_total"] = np.nan
    row["tree_pred_point_total_reverse"] = np.nan

    for col in _TREE_CURATED_FEATURES:
        row[f"A_tree_{col}"] = np.nan
        row[f"B_tree_{col}"] = np.nan
        row[f"diff_tree_{col}"] = np.nan

    row["matchup_off_vs_def_a"] = np.nan
    row["matchup_off_vs_def_b"] = np.nan


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _safe_lookup(
    idx: pd.DataFrame | None, team_id: int, col: str
) -> float:
    """Look up a value from an indexed DataFrame, returning NaN on failure."""
    if idx is None or col not in idx.columns:
        return np.nan
    try:
        val = idx.at[team_id, col]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        return float(val) if not pd.isna(val) else np.nan
    except (KeyError, TypeError, ValueError):
        return np.nan


def _safe_lookup_str(
    idx: pd.DataFrame | None, team_id: int, col: str
) -> str | None:
    """Look up a string value from an indexed DataFrame, returning None on failure."""
    if idx is None or col not in idx.columns:
        return None
    try:
        val = idx.at[team_id, col]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        if pd.isna(val):
            return None
        return str(val)
    except (KeyError, TypeError, ValueError):
        return None


def _is_nan(val: object) -> bool:
    """Check if a value is NaN (handles non-float types)."""
    try:
        return pd.isna(val)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Entry point — build and validate dataset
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

    builder = Stage2DatasetBuilder(data=loader)

    # Build for a small subset first as a smoke test
    test_seasons = [2024]
    print(f"\n{'=' * 60}")
    print(f"  Stage 2 Dataset Builder — Smoke Test (seasons={test_seasons})")
    print(f"{'=' * 60}")

    df = builder.build_dataset(genders=["M"], seasons=test_seasons)

    counts = [0, 0]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        counts[0 if condition else 1] += 1

    # 1. Non-empty
    _check("Non-empty result", len(df) > 0, f"{len(df)} rows")

    # 2. Target column present and valid
    _check("target_a_wins present", "target_a_wins" in df.columns)
    _check(
        "target_a_wins is 0 or 1",
        set(df["target_a_wins"].unique()).issubset({0, 1}),
    )

    # 3. CF features present
    _check("cf_prob_a_wins non-NaN", df["cf_prob_a_wins"].notna().all())

    # 4. NCF features present
    _check("ncf_prob_a_wins non-NaN", df["ncf_prob_a_wins"].notna().all())

    # 5. ELO features present
    _check("A_elo_k25 non-NaN", df["A_elo_k25"].notna().all())

    # 6. Seeds present
    _check("A_seed non-NaN", df["A_seed"].notna().all())
    _check("seed_diff non-NaN", df["seed_diff"].notna().all())

    # 7. Tree features present for 2024
    _check("has_tree_features == 1", (df["has_tree_features"] == 1).all())
    _check(
        "tree_pred_point_diff non-NaN",
        df["tree_pred_point_diff"].notna().all(),
    )

    # 8. Massey features present for M/2024
    _check("has_massey_features == 1", (df["has_massey_features"] == 1).all())

    # 9. Antisymmetry check for CF
    sym_err = (df["cf_prob_a_wins"] + df["cf_prob_b_wins"] - 1.0).abs()
    _check(
        "CF antisymmetry (mean error < 0.10)",
        sym_err.mean() < 0.10,
        f"mean_err={sym_err.mean():.4f}",
    )

    # 10. Canonical orientation check
    _check(
        "TeamA < TeamB for all rows",
        (df["TeamA"] < df["TeamB"]).all(),
    )

    # 11. Tournament round check
    _check("tournament_round present", "tournament_round" in df.columns)
    _check(
        "tournament_round in [0..6]",
        df["tournament_round"].isin(range(7)).all(),
        f"unique={sorted(df['tournament_round'].unique())}",
    )

    # 12. same_region has non-trivial distribution
    _check(
        "same_region has both 0 and 1",
        set(df["same_region"].unique()) == {0, 1},
        f"unique={sorted(df['same_region'].unique())}",
    )

    print(f"\n{'=' * 60}")
    print(f"  Results: {counts[0]} passed, {counts[1]} failed")
    print(f"{'=' * 60}")

    print(f"\n  Columns ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        nan_pct = df[col].isna().mean() * 100
        print(f"    {i:3d}. {col:<45s} NaN: {nan_pct:.1f}%")

    sys.exit(0 if counts[1] == 0 else 1)
