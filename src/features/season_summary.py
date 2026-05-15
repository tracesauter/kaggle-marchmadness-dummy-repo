"""
season_summary.py — Compact per-team season summary features for March Madness 2026.

Computes lightweight per-team aggregate statistics from compact regular-season
results only (no detailed box scores required). Available for ALL seasons
back to 1985 (men) and 1998 (women).

These features provide a baseline set of team-level signals even for seasons
without detailed box-score data. For seasons with box scores, the tree ensemble
per-team features provide richer information, but these compact features are
still included as a consistent baseline across all seasons.

Provides:
  - compute_season_summary: per-team summary for one (season, gender).

Usage:
    from src.features.season_summary import compute_season_summary

    df = compute_season_summary(season=2024, gender="M", data=loader)
    # DataFrame: TeamID + ~10 feature columns
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)

# Minimum games required for inclusion.
_MIN_GAMES: int = 3

# Pythagorean exponent for college basketball (commonly ~10-11).
_PYTHAGOREAN_EXP: float = 10.25


def compute_season_summary(
    season: int,
    gender: str,
    data: MarchMadnessData,
    day_num_cutoff: int = 132,
) -> pd.DataFrame:
    """Compute per-team season summary from compact results.

    Parameters
    ----------
    season:
        Season year (e.g., 2024).
    gender:
        'M' for men, 'W' for women.
    data:
        Loaded and validated MarchMadnessData instance.
    day_num_cutoff:
        Inclusive upper bound on DayNum. Defaults to 132 (end of regular
        season). Games beyond this cutoff are excluded.

    Returns
    -------
    pd.DataFrame
        One row per team (with at least 3 games). Columns: TeamID,
        win_rate, pts_per_game, opp_pts_per_game, margin_avg, score_std,
        games_played, pythagorean_wp, sos_win_rate.
    """
    d = data.march_madness_data
    if d is None:
        raise RuntimeError("Data not loaded. Call load_all_data() first.")

    if gender == "M":
        reg_compact = d.m_reg_compact
    elif gender == "W":
        reg_compact = d.w_reg_compact
    else:
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    games = reg_compact[
        (reg_compact["Season"] == season) & (reg_compact["DayNum"] <= day_num_cutoff)
    ].copy()

    if games.empty:
        logger.warning("No games for season=%d, gender=%s.", season, gender)
        return pd.DataFrame(
            columns=[
                "TeamID",
                "win_rate",
                "pts_per_game",
                "opp_pts_per_game",
                "margin_avg",
                "score_std",
                "games_played",
                "pythagorean_wp",
                "sos_win_rate",
            ]
        )

    # Unpivot to per-team rows
    team_rows = _unpivot_games(games)

    # Aggregate per team
    stats = _aggregate_per_team(team_rows)

    # Add Pythagorean win expectancy
    stats["pythagorean_wp"] = _pythagorean_win_pct(
        stats["pts_per_game"], stats["opp_pts_per_game"]
    )

    # Add strength of schedule (mean opponent win rate)
    stats = _add_sos(stats, team_rows)

    # Filter by minimum games
    stats = stats[stats["games_played"] >= _MIN_GAMES].reset_index(drop=True)

    logger.info(
        "Season summary: season=%d, gender=%s, teams=%d.",
        season,
        gender,
        len(stats),
    )

    return stats


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _unpivot_games(games: pd.DataFrame) -> pd.DataFrame:
    """Create two rows per game (one per team perspective)."""
    win_rows = pd.DataFrame(
        {
            "TeamID": games["WTeamID"].values,
            "OppID": games["LTeamID"].values,
            "score": games["WScore"].astype(np.float64).values,
            "opp_score": games["LScore"].astype(np.float64).values,
            "is_win": np.int8(1),
        }
    )
    lose_rows = pd.DataFrame(
        {
            "TeamID": games["LTeamID"].values,
            "OppID": games["WTeamID"].values,
            "score": games["LScore"].astype(np.float64).values,
            "opp_score": games["WScore"].astype(np.float64).values,
            "is_win": np.int8(0),
        }
    )
    return pd.concat([win_rows, lose_rows], ignore_index=True)


def _aggregate_per_team(team_rows: pd.DataFrame) -> pd.DataFrame:
    """Compute per-team averages."""
    team_rows["margin"] = team_rows["score"] - team_rows["opp_score"]

    grouped = team_rows.groupby("TeamID")
    stats = pd.DataFrame(
        {
            "win_rate": grouped["is_win"].mean(),
            "pts_per_game": grouped["score"].mean(),
            "opp_pts_per_game": grouped["opp_score"].mean(),
            "margin_avg": grouped["margin"].mean(),
            "score_std": grouped["score"].std(ddof=0),
            "games_played": grouped["score"].count(),
        }
    ).reset_index()

    return stats


def _pythagorean_win_pct(
    pts_scored: pd.Series,
    pts_allowed: pd.Series,
    exponent: float = _PYTHAGOREAN_EXP,
) -> pd.Series:
    """Compute Pythagorean win expectancy.

    Formula: pts_scored^exp / (pts_scored^exp + pts_allowed^exp)
    """
    scored_exp = pts_scored**exponent
    allowed_exp = pts_allowed**exponent
    denom = scored_exp + allowed_exp
    return np.where(denom > 0, scored_exp / denom, np.nan)


def _add_sos(stats: pd.DataFrame, team_rows: pd.DataFrame) -> pd.DataFrame:
    """Add strength-of-schedule feature: mean opponent win rate.

    For each team, compute the average win rate of all opponents they faced
    during the season.
    """
    # Get each team's win rate as a lookup
    win_rate_map = stats.set_index("TeamID")["win_rate"]

    # Map opponent win rate onto each game row
    team_rows = team_rows.copy()
    team_rows["opp_win_rate"] = team_rows["OppID"].map(win_rate_map)

    # Average opponent win rate per team
    sos = (
        team_rows.groupby("TeamID")["opp_win_rate"]
        .mean()
        .rename("sos_win_rate")
        .reset_index()
    )

    return stats.merge(sos, on="TeamID", how="left")


# ---------------------------------------------------------------------------
# Entry point — demo and sanity checks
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

    print("\n" + "=" * 60)
    print("  Season Summary — Sanity Checks")
    print("=" * 60)

    # 1. M/2024
    df = compute_season_summary(2024, "M", loader)
    _check("M/2024 non-empty", len(df) > 0, f"{len(df)} teams")

    # 2. Expected columns
    expected = {
        "TeamID",
        "win_rate",
        "pts_per_game",
        "opp_pts_per_game",
        "margin_avg",
        "score_std",
        "games_played",
        "pythagorean_wp",
        "sos_win_rate",
    }
    _check("Expected columns", set(df.columns) == expected)

    # 3. Win rate in [0, 1]
    _check(
        "Win rate in [0, 1]",
        bool((df["win_rate"] >= 0).all() and (df["win_rate"] <= 1).all()),
    )

    # 4. Pythagorean in [0, 1]
    valid_pyth = df["pythagorean_wp"].dropna()
    _check(
        "Pythagorean in [0, 1]",
        bool((valid_pyth >= 0).all() and (valid_pyth <= 1).all()),
    )

    # 5. SOS in [0, 1]
    valid_sos = df["sos_win_rate"].dropna()
    _check(
        "SOS win rate in [0, 1]",
        bool((valid_sos >= 0).all() and (valid_sos <= 1).all()),
    )

    # 6. SOS mean near 0.5
    sos_mean = valid_sos.mean()
    _check(
        "SOS mean near 0.5",
        abs(sos_mean - 0.5) < 0.05,
        f"mean={sos_mean:.4f}",
    )

    # 7. Early season (M/1990)
    df_1990 = compute_season_summary(1990, "M", loader)
    _check("M/1990 (pre-boxscore) works", len(df_1990) > 0, f"{len(df_1990)} teams")

    # 8. Women
    df_w = compute_season_summary(2024, "W", loader)
    _check("W/2024 non-empty", len(df_w) > 0, f"{len(df_w)} teams")

    # 9. Games played >= MIN_GAMES
    _check(
        "All teams have >= 3 games",
        bool((df["games_played"] >= 3).all()),
    )

    print(f"\n{'=' * 60}")
    print(f"  Results: {counts[0]} passed, {counts[1]} failed")
    print(f"{'=' * 60}")

    print("\n  Sample output (M/2024, first 5 rows):")
    print(df.head().to_string(index=False))
    print(f"\n  Stats:\n{df.describe().to_string()}")

    sys.exit(0 if counts[1] == 0 else 1)
