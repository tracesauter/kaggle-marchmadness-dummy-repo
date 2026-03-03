"""
conference_features.py — Conference tournament and clutch performance features.

This module engineers features that capture a team's conference tournament
performance and "X-factor" — its ability to win in high-stakes and close-game
situations. These features provide contextual signals for the Stage 2
tournament prediction meta-model.

Provides:
  - ConferenceTournamentAnalyzer: determines championship placements (1st, 2nd,
    3rd/4th) from the flat conference tournament game records.
  - ConferenceFeatureBuilder: computes all conference-related and clutch features
    for one (season, gender) combination.
  - compute_conference_features: convenience function for a single season/gender.
  - compute_all_conference_features: batch function across multiple seasons/genders.

Conference tournament data is available from 2001 (men) and 2002 (women).
For earlier seasons and the current incomplete season (2026), tournament-specific
features are NaN while close-game features are still computed from the regular
season.

Usage:
    from src.features.conference_features import compute_conference_features
    from src.features.conference_features import compute_all_conference_features

    # Single season/gender:
    df = compute_conference_features(season=2024, gender="M", data=loader)

    # Batch:
    results = compute_all_conference_features(
        seasons=list(range(2003, 2026)),
        data=loader,
        genders=["M", "W"],
    )
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData, MarchMadnessDataClass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conference Tournament Analyzer
# ---------------------------------------------------------------------------


class ConferenceTournamentAnalyzer:
    """Determines conference tournament placements from bracket game data.

    For each conference tournament in a season, identifies:
      - Champion (1st): winner of the championship game
      - Runner-up (2nd): loser of the championship game
      - Semifinalists (3rd/4th): losers of the semifinal games

    The championship game is identified as the single game on the latest
    DayNum for a given (Season, ConfAbbrev). If multiple games occur on
    the last day (e.g., COVID-2020 incomplete tournaments), no placements
    are assigned for that conference.
    """

    def analyze_conference(
        self,
        conf_games: pd.DataFrame,
    ) -> dict[int, int]:
        """Determine placements for one conference tournament.

        Parameters
        ----------
        conf_games:
            Conference tournament games filtered to a single
            (Season, ConfAbbrev). Expected columns: DayNum, WTeamID,
            LTeamID.

        Returns
        -------
        dict mapping TeamID → placement (1=champion, 2=runner-up,
        3=semifinalist). Empty dict if the tournament is incomplete
        or has no games.
        """
        if conf_games.empty:
            return {}

        max_day = conf_games["DayNum"].max()
        final_day_games = conf_games[conf_games["DayNum"] == max_day]

        # Incomplete tournament: multiple games on the last day means the
        # tournament was cancelled before reaching a single championship game.
        if len(final_day_games) != 1:
            return {}

        championship = final_day_games.iloc[0]
        champion: int = int(championship["WTeamID"])
        runner_up: int = int(championship["LTeamID"])

        placements: dict[int, int] = {
            champion: 1,
            runner_up: 2,
        }

        # Identify semifinalists: losers of the last game each finalist won
        # before the championship.
        pre_champ = conf_games[conf_games["DayNum"] < max_day]
        for finalist in (champion, runner_up):
            finalist_wins = pre_champ[pre_champ["WTeamID"] == finalist]
            if finalist_wins.empty:
                continue
            last_win = finalist_wins.loc[finalist_wins["DayNum"].idxmax()]
            semifinalist = int(last_win["LTeamID"])
            if semifinalist not in placements:
                placements[semifinalist] = 3

        return placements


# ---------------------------------------------------------------------------
# Conference Feature Builder
# ---------------------------------------------------------------------------


class ConferenceFeatureBuilder:
    """Computes conference tournament and clutch performance features.

    For a given (season, gender), produces a DataFrame with one row per team
    active that season, containing features about:
      - Close-game win rate (clutch / "X-factor")
      - Conference tournament performance vs regular season (momentum)
      - Conference tournament placement indicators
      - Conference standing overperformance

    Parameters
    ----------
    close_game_threshold:
        Maximum point margin to classify a game as "close". Default 4.
    """

    def __init__(self, close_game_threshold: int = 4) -> None:
        self.close_game_threshold = close_game_threshold
        self._analyzer = ConferenceTournamentAnalyzer()

    def compute(
        self,
        season: int,
        gender: str,
        data: MarchMadnessData,
    ) -> pd.DataFrame:
        """Compute all conference/clutch features for one season and gender.

        Parameters
        ----------
        season:
            Season year (e.g., 2024).
        gender:
            'M' for men, 'W' for women.
        data:
            Loaded MarchMadnessData instance (load_all_data must have been
            called; validate_data is recommended but not required).

        Returns
        -------
        pd.DataFrame
            One row per team active in this season. Columns: Season, TeamID,
            plus all feature columns. Teams without conference tournament data
            receive NaN for tournament-specific features.
        """
        d = data.march_madness_data
        assert d is not None, "Data must be loaded before computing features"
        reg_compact, conf_tourney_games, team_conferences = self._get_gender_data(
            gender, d
        )

        # Base: all teams active this season
        season_teams = team_conferences[team_conferences["Season"] == season][
            ["TeamID"]
        ].copy()
        season_teams["Season"] = season

        if season_teams.empty:
            logger.warning("No teams found for season=%d, gender=%s", season, gender)
            return season_teams

        # Compute each feature group
        close_game_df = self._compute_close_game_features(season, reg_compact)
        reg_margin_df = self._compute_reg_season_margin(
            season, reg_compact, conf_tourney_games
        )
        conf_perf_df = self._compute_conf_tourney_performance(
            season, reg_compact, conf_tourney_games
        )
        placements_df = self._compute_conf_tourney_placements(
            season, conf_tourney_games
        )
        standings_df = self._compute_conf_standing_rank(
            season, reg_compact, team_conferences, conf_tourney_games
        )

        # Merge all onto the base team DataFrame
        result = season_teams
        for df in [
            close_game_df,
            reg_margin_df,
            conf_perf_df,
            placements_df,
            standings_df,
        ]:
            if not df.empty and "TeamID" in df.columns:
                result = result.merge(df, on="TeamID", how="left")

        # Derived features
        if (
            "conf_tourney_margin_avg" in result.columns
            and "reg_season_margin_avg" in result.columns
        ):
            result["conf_tourney_vs_reg_margin_delta"] = (
                result["conf_tourney_margin_avg"] - result["reg_season_margin_avg"]
            )
        else:
            result["conf_tourney_vs_reg_margin_delta"] = np.nan

        if (
            "conf_standing_rank" in result.columns
            and "conf_tourney_placement" in result.columns
        ):
            result["conf_tourney_overperformance"] = (
                result["conf_standing_rank"] - result["conf_tourney_placement"]
            )
        else:
            result["conf_tourney_overperformance"] = np.nan

        logger.info(
            "Conference features computed: season=%d, gender=%s, teams=%d, "
            "conf_tourney_participants=%d",
            season,
            gender,
            len(result),
            int(result["conf_tourney_games_played"].notna().sum())
            if "conf_tourney_games_played" in result.columns
            else 0,
        )

        return result.reset_index(drop=True)

    # -------------------------------------------------------------------
    # Gender data routing
    # -------------------------------------------------------------------

    @staticmethod
    def _get_gender_data(
        gender: str,
        d: MarchMadnessDataClass,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return (reg_compact, conf_tourney_games, team_conferences)."""
        if gender == "M":
            return (
                d.m_reg_compact,
                d.m_conf_tourney_games,
                d.m_team_conferences,
            )
        if gender == "W":
            return (
                d.w_reg_compact,
                d.w_conf_tourney_games,
                d.w_team_conferences,
            )
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    # -------------------------------------------------------------------
    # Close-game features
    # -------------------------------------------------------------------

    def _compute_close_game_features(
        self,
        season: int,
        reg_compact: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute close-game win rate and count for each team.

        A "close game" is one decided by <= close_game_threshold points.
        This captures a team's clutch ability under pressure.
        """
        games = reg_compact[reg_compact["Season"] == season].copy()
        if games.empty:
            return pd.DataFrame(
                columns=["TeamID", "close_game_count", "close_game_win_rate"]
            )

        games["margin"] = games["WScore"] - games["LScore"]
        close = games[games["margin"] <= self.close_game_threshold]

        all_team_ids = pd.Index(
            sorted(set(games["WTeamID"]) | set(games["LTeamID"])),
            name="TeamID",
        )

        close_wins = close.groupby("WTeamID").size()
        close_losses = close.groupby("LTeamID").size()

        df = pd.DataFrame(index=all_team_ids)
        df["close_wins"] = close_wins.reindex(all_team_ids, fill_value=0)
        df["close_losses"] = close_losses.reindex(all_team_ids, fill_value=0)
        df["close_game_count"] = df["close_wins"] + df["close_losses"]
        df["close_game_win_rate"] = np.where(
            df["close_game_count"] > 0,
            df["close_wins"] / df["close_game_count"],
            np.nan,
        )

        return (
            df[["close_game_count", "close_game_win_rate"]]
            .reset_index()
            .rename(columns={"index": "TeamID"})
        )

    # -------------------------------------------------------------------
    # Regular season margin (excluding conference tournament games)
    # -------------------------------------------------------------------

    def _compute_reg_season_margin(
        self,
        season: int,
        reg_compact: pd.DataFrame,
        conf_tourney_games: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute average point margin in regular season, excluding conf tourney."""
        games = reg_compact[reg_compact["Season"] == season].copy()
        if games.empty:
            return pd.DataFrame(columns=["TeamID", "reg_season_margin_avg"])

        # Anti-join: remove conference tournament games
        ct = conf_tourney_games[conf_tourney_games["Season"] == season]
        if not ct.empty:
            join_cols = ["DayNum", "WTeamID", "LTeamID"]
            ct_keys = ct[join_cols].drop_duplicates()
            merged = games.merge(ct_keys, on=join_cols, how="left", indicator=True)
            games = merged[merged["_merge"] == "left_only"].drop(columns="_merge")

        if games.empty:
            return pd.DataFrame(columns=["TeamID", "reg_season_margin_avg"])

        # Unpivot: winner perspective
        w_margin = (games["WScore"] - games["LScore"]).values
        l_margin = (games["LScore"] - games["WScore"]).values

        w_rows = pd.DataFrame(
            {
                "TeamID": games["WTeamID"].values,
                "margin": w_margin,
            }
        )
        l_rows = pd.DataFrame(
            {
                "TeamID": games["LTeamID"].values,
                "margin": l_margin,
            }
        )
        all_rows = pd.concat([w_rows, l_rows], ignore_index=True)

        agg = (
            all_rows.groupby("TeamID")["margin"]
            .mean()
            .rename("reg_season_margin_avg")
            .reset_index()
        )
        return agg

    # -------------------------------------------------------------------
    # Conference tournament performance
    # -------------------------------------------------------------------

    def _compute_conf_tourney_performance(
        self,
        season: int,
        reg_compact: pd.DataFrame,
        conf_tourney_games: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute performance metrics from conference tournament games.

        Joins conference tournament games (which lack scores) to the regular
        season compact results to obtain scores.
        """
        ct = conf_tourney_games[conf_tourney_games["Season"] == season]
        empty_cols = [
            "TeamID",
            "conf_tourney_games_played",
            "conf_tourney_win_rate",
            "conf_tourney_margin_avg",
        ]
        if ct.empty:
            return pd.DataFrame(columns=empty_cols)

        # Join to reg_compact for scores
        season_games = reg_compact[reg_compact["Season"] == season]
        join_cols = ["Season", "DayNum", "WTeamID", "LTeamID"]
        scored = ct.merge(season_games, on=join_cols, how="left")

        # Drop any rows where the join failed (shouldn't happen, but safety)
        scored = scored.dropna(subset=["WScore", "LScore"])
        if scored.empty:
            return pd.DataFrame(columns=empty_cols)

        # Unpivot: winner perspective
        w_rows = pd.DataFrame(
            {
                "TeamID": scored["WTeamID"].values,
                "team_score": scored["WScore"].values,
                "opp_score": scored["LScore"].values,
                "won": 1,
            }
        )
        l_rows = pd.DataFrame(
            {
                "TeamID": scored["LTeamID"].values,
                "team_score": scored["LScore"].values,
                "opp_score": scored["WScore"].values,
                "won": 0,
            }
        )
        all_rows = pd.concat([w_rows, l_rows], ignore_index=True)
        all_rows["margin"] = all_rows["team_score"] - all_rows["opp_score"]

        agg = all_rows.groupby("TeamID").agg(
            conf_tourney_games_played=("won", "count"),
            conf_tourney_win_rate=("won", "mean"),
            conf_tourney_margin_avg=("margin", "mean"),
        )
        return agg.reset_index()

    # -------------------------------------------------------------------
    # Conference tournament placements
    # -------------------------------------------------------------------

    def _compute_conf_tourney_placements(
        self,
        season: int,
        conf_tourney_games: pd.DataFrame,
    ) -> pd.DataFrame:
        """Determine conference tournament placements for each team."""
        ct = conf_tourney_games[conf_tourney_games["Season"] == season]
        placement_cols = [
            "TeamID",
            "won_conf_tourney",
            "conf_tourney_runner_up",
            "conf_tourney_semifinalist",
            "conf_tourney_placement",
        ]
        if ct.empty:
            return pd.DataFrame(columns=placement_cols)

        all_placements: list[dict[str, int]] = []
        for _conf, conf_df in ct.groupby("ConfAbbrev"):
            placements = self._analyzer.analyze_conference(conf_df)
            for team_id, placement in placements.items():
                all_placements.append(
                    {
                        "TeamID": team_id,
                        "conf_tourney_placement": placement,
                    }
                )

        if not all_placements:
            return pd.DataFrame(columns=placement_cols)

        df = pd.DataFrame(all_placements)
        df["won_conf_tourney"] = (df["conf_tourney_placement"] == 1).astype(int)
        df["conf_tourney_runner_up"] = (df["conf_tourney_placement"] == 2).astype(int)
        df["conf_tourney_semifinalist"] = (df["conf_tourney_placement"] == 3).astype(
            int
        )

        return df

    # -------------------------------------------------------------------
    # Conference standing rank
    # -------------------------------------------------------------------

    def _compute_conf_standing_rank(
        self,
        season: int,
        reg_compact: pd.DataFrame,
        team_conferences: pd.DataFrame,
        conf_tourney_games: pd.DataFrame,
    ) -> pd.DataFrame:
        """Rank teams within their conference by in-conference regular season win rate.

        Conference tournament games are excluded so the ranking reflects only
        the regular season schedule.
        """
        tc_season = team_conferences[team_conferences["Season"] == season]
        if tc_season.empty:
            return pd.DataFrame(columns=["TeamID", "conf_standing_rank"])

        team_conf_map = tc_season.set_index("TeamID")["ConfAbbrev"]

        games = reg_compact[reg_compact["Season"] == season].copy()
        if games.empty:
            return pd.DataFrame(columns=["TeamID", "conf_standing_rank"])

        # Map conferences for both teams
        games["WConf"] = games["WTeamID"].map(team_conf_map)
        games["LConf"] = games["LTeamID"].map(team_conf_map)

        # Keep only intra-conference games
        intra = games[games["WConf"] == games["LConf"]].copy()

        # Remove conference tournament games via anti-join
        ct = conf_tourney_games[conf_tourney_games["Season"] == season]
        if not ct.empty and not intra.empty:
            join_cols = ["DayNum", "WTeamID", "LTeamID"]
            ct_keys = ct[join_cols].drop_duplicates()
            merged = intra.merge(ct_keys, on=join_cols, how="left", indicator=True)
            intra = merged[merged["_merge"] == "left_only"].drop(columns="_merge")

        if intra.empty:
            return pd.DataFrame(columns=["TeamID", "conf_standing_rank"])

        # Count wins and losses per team within conference
        wins = intra.groupby("WTeamID").size().rename("conf_wins")
        losses = intra.groupby("LTeamID").size().rename("conf_losses")

        standings = tc_season[["TeamID", "ConfAbbrev"]].copy()
        standings = standings.set_index("TeamID")
        standings["conf_wins"] = wins.reindex(standings.index, fill_value=0)
        standings["conf_losses"] = losses.reindex(standings.index, fill_value=0)
        standings["conf_games"] = standings["conf_wins"] + standings["conf_losses"]
        standings["conf_win_rate"] = np.where(
            standings["conf_games"] > 0,
            standings["conf_wins"] / standings["conf_games"],
            np.nan,
        )

        # Rank within conference (1 = best, ties get same rank)
        standings["conf_standing_rank"] = standings.groupby("ConfAbbrev")[
            "conf_win_rate"
        ].rank(ascending=False, method="min")

        # Convert to nullable int for clean output
        result = standings[["conf_standing_rank"]].copy()
        result["conf_standing_rank"] = result["conf_standing_rank"].astype("Int64")
        return result.reset_index()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def compute_conference_features(
    season: int,
    gender: str,
    data: MarchMadnessData,
    builder: ConferenceFeatureBuilder | None = None,
) -> pd.DataFrame:
    """Compute conference/clutch features for a single season and gender.

    Parameters
    ----------
    season:
        Season year (e.g., 2024).
    gender:
        'M' for men, 'W' for women.
    data:
        Loaded MarchMadnessData instance.
    builder:
        Optional pre-configured ConferenceFeatureBuilder instance.

    Returns
    -------
    pd.DataFrame with columns Season, TeamID, and all feature columns.
    """
    if builder is None:
        builder = ConferenceFeatureBuilder()
    return builder.compute(season, gender, data)


def compute_all_conference_features(
    seasons: list[int],
    data: MarchMadnessData,
    genders: list[str] | None = None,
) -> dict[tuple[str, int], pd.DataFrame]:
    """Compute conference/clutch features for multiple seasons and genders.

    Parameters
    ----------
    seasons:
        List of season years.
    data:
        Loaded MarchMadnessData instance.
    genders:
        List of genders to process. Defaults to ["M", "W"].

    Returns
    -------
    dict mapping (gender, season) to the corresponding feature DataFrame.
    """
    if genders is None:
        genders = ["M", "W"]
    builder = ConferenceFeatureBuilder()
    results: dict[tuple[str, int], pd.DataFrame] = {}
    for gender in genders:
        for season in seasons:
            results[(gender, season)] = builder.compute(season, gender, data)
    return results


# ---------------------------------------------------------------------------
# Sanity checks (run as __main__)
# ---------------------------------------------------------------------------


def _run_sanity_checks() -> None:
    """Validate conference features against known data points."""
    from src.data_loading import MarchMadnessData

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    errors: list[str] = []
    warnings: list[str] = []

    # ------------------------------------------------------------------
    # Check 1: Basic column presence and types for a normal season
    # ------------------------------------------------------------------
    logger.info("Check 1: Column presence for M/2024")
    df_2024 = compute_conference_features(2024, "M", loader)
    expected_cols = {
        "Season",
        "TeamID",
        "close_game_count",
        "close_game_win_rate",
        "conf_tourney_games_played",
        "conf_tourney_win_rate",
        "conf_tourney_margin_avg",
        "reg_season_margin_avg",
        "conf_tourney_vs_reg_margin_delta",
        "won_conf_tourney",
        "conf_tourney_runner_up",
        "conf_tourney_semifinalist",
        "conf_tourney_placement",
        "conf_standing_rank",
        "conf_tourney_overperformance",
    }
    missing_cols = expected_cols - set(df_2024.columns)
    if missing_cols:
        errors.append(f"Missing columns in output: {missing_cols}")
    else:
        logger.info("  All expected columns present")

    # ------------------------------------------------------------------
    # Check 2: No NaN in Season or TeamID
    # ------------------------------------------------------------------
    logger.info("Check 2: No NaN in Season/TeamID")
    if df_2024["Season"].isna().any():
        errors.append("NaN values found in Season column")
    if df_2024["TeamID"].isna().any():
        errors.append("NaN values found in TeamID column")

    # ------------------------------------------------------------------
    # Check 3: close_game_win_rate in [0, 1] where non-NaN
    # ------------------------------------------------------------------
    logger.info("Check 3: close_game_win_rate bounds")
    valid_rates = df_2024["close_game_win_rate"].dropna()
    if not valid_rates.empty:
        if valid_rates.min() < 0 or valid_rates.max() > 1:
            errors.append(
                f"close_game_win_rate outside [0,1]: "
                f"min={valid_rates.min()}, max={valid_rates.max()}"
            )
        else:
            logger.info(
                "  close_game_win_rate in [0,1]: min=%.3f, max=%.3f",
                valid_rates.min(),
                valid_rates.max(),
            )

    # ------------------------------------------------------------------
    # Check 4: At most one conference champion per conference per season
    # ------------------------------------------------------------------
    logger.info("Check 4: Conference champion uniqueness")
    champions = df_2024[df_2024["won_conf_tourney"] == 1]
    d = loader.march_madness_data
    assert d is not None
    tc = d.m_team_conferences
    champ_confs = champions.merge(
        tc[tc["Season"] == 2024][["TeamID", "ConfAbbrev"]],
        on="TeamID",
        how="left",
    )
    dup_conf_champs = champ_confs["ConfAbbrev"].value_counts()
    multi_champs = dup_conf_champs[dup_conf_champs > 1]
    if not multi_champs.empty:
        errors.append(f"Multiple champions in conferences: {multi_champs.to_dict()}")
    else:
        logger.info("  %d unique conference champions", len(champions))

    # ------------------------------------------------------------------
    # Check 5: Placement values in {1, 2, 3, NaN}
    # ------------------------------------------------------------------
    logger.info("Check 5: conf_tourney_placement values")
    valid_placements = df_2024["conf_tourney_placement"].dropna().unique()
    unexpected = set(valid_placements) - {1, 2, 3}
    if unexpected:
        errors.append(f"Unexpected placement values: {unexpected}")
    else:
        logger.info("  Placements: %s", sorted(valid_placements))

    # ------------------------------------------------------------------
    # Check 6: Pre-conference-tourney season (M/1990) has NaN for tourney
    #           features but valid close-game features
    # ------------------------------------------------------------------
    logger.info("Check 6: Pre-tournament season (M/1990)")
    df_1990 = compute_conference_features(1990, "M", loader)
    if not df_1990.empty:
        tourney_cols = [
            "conf_tourney_games_played",
            "conf_tourney_win_rate",
            "conf_tourney_margin_avg",
            "won_conf_tourney",
            "conf_tourney_runner_up",
            "conf_tourney_semifinalist",
            "conf_tourney_placement",
        ]
        for col in tourney_cols:
            if col in df_1990.columns and df_1990[col].notna().any():
                errors.append(
                    f"Season 1990 should have all NaN for {col}, "
                    f"but found {df_1990[col].notna().sum()} non-NaN values"
                )
        if df_1990["close_game_count"].sum() == 0:
            warnings.append("Season 1990 has zero close games (unexpected)")
        else:
            logger.info(
                "  Season 1990: tourney features NaN, close_game_count sum=%d",
                df_1990["close_game_count"].sum(),
            )

    # ------------------------------------------------------------------
    # Check 7: COVID 2020 — ACC had incomplete tournament
    # ------------------------------------------------------------------
    logger.info("Check 7: COVID 2020 handling")
    df_2020 = compute_conference_features(2020, "M", loader)
    # Some conferences completed their tournaments, some didn't
    if not df_2020.empty:
        has_placements = df_2020["conf_tourney_placement"].notna().sum()
        has_tourney_games = df_2020["conf_tourney_games_played"].notna().sum()
        logger.info(
            "  Season 2020: %d teams with placements, %d with tourney games",
            has_placements,
            has_tourney_games,
        )
        # There should be more teams with tourney games than placements
        # because some tournaments were incomplete
        if has_tourney_games < has_placements:
            warnings.append("2020: fewer teams with tourney games than placements")

    # ------------------------------------------------------------------
    # Check 8: Women's data works
    # ------------------------------------------------------------------
    logger.info("Check 8: Women's data (W/2024)")
    df_w2024 = compute_conference_features(2024, "W", loader)
    if df_w2024.empty:
        errors.append("Women's 2024 returned empty DataFrame")
    else:
        w_champions = df_w2024[df_w2024["won_conf_tourney"] == 1]
        logger.info(
            "  Women 2024: %d teams, %d champions",
            len(df_w2024),
            len(w_champions),
        )

    # ------------------------------------------------------------------
    # Check 9: Batch function works
    # ------------------------------------------------------------------
    logger.info("Check 9: Batch compute (M, 2022-2024)")
    batch_results = compute_all_conference_features(
        seasons=[2022, 2023, 2024],
        data=loader,
        genders=["M"],
    )
    if len(batch_results) != 3:
        errors.append(f"Batch should return 3 results, got {len(batch_results)}")
    else:
        logger.info("  Batch returned %d DataFrames", len(batch_results))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n=== Sanity Check Summary ===")
    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for i, e in enumerate(errors, 1):
            print(f"  [{i}] {e}")
    else:
        print("No errors found.")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for i, w in enumerate(warnings, 1):
            print(f"  [{i}] {w}")

    # Print sample output for manual inspection
    print("\n=== Sample Output: M/2024 (first 10 rows) ===")
    print(df_2024.head(10).to_string(index=False))

    print("\n=== Feature Summary: M/2024 ===")
    print(df_2024.describe().to_string())


if __name__ == "__main__":
    _run_sanity_checks()
