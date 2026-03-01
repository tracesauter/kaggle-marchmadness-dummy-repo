"""
elo.py — ELO feature engineering for March Madness 2026.

This module provides:
  - ConferenceEloSeeder: seeds per-team initial ELO ratings at the start of a
    season using prior-season conference strength signals, so that in-season ELO
    updates converge faster on meaningful ratings.

Conference strength is computed independently for men's and women's data
(the caller passes the appropriate gender-specific DataFrames). Men's TeamIDs
(1000–1999) and women's TeamIDs (3000–3999) never mix.

Usage:
    from src.features.elo import ConferenceEloSeeder

    seeder = ConferenceEloSeeder()

    initial_elos_m = seeder.get_initial_elos(
        season=2026,
        reg_results=data.m_reg_compact,
        team_conferences=data.m_team_conferences,
        tourney_seeds=data.m_tourney_seeds,
    )

    initial_elos_w = seeder.get_initial_elos(
        season=2026,
        reg_results=data.w_reg_compact,
        team_conferences=data.w_team_conferences,
        tourney_seeds=data.w_tourney_seeds,
    )
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ConferenceEloSeeder:
    """Seeds per-team initial ELO ratings using prior-season conference strength.

    Two signals from the prior season inform conference strength:

    1. **Out-of-conference (OOC) win rate**: fraction of games played against
       teams from *other* conferences that a conference won. This is a direct
       cross-conference performance measure and provides the most data.

    2. **Tournament representation density**: fraction of a conference's teams
       that earned NCAA tournament bids. Captures "elite team density" in
       cases where OOC schedules may be limited or unbalanced.

    The two signals are blended, z-score normalised, then mapped through
    ``tanh`` to a bounded ELO nudge in ``[-max_delta, +max_delta]``.

    Parameters
    ----------
    base_elo:
        Starting ELO assigned to all teams before any nudge is applied.
    max_delta:
        Maximum absolute ELO nudge applied to any team. The nudge is
        bounded within ``[-max_delta, +max_delta]`` via the tanh mapping.
    ooc_weight:
        Weight given to the OOC win-rate signal when forming the composite
        conference-strength score. ``tourney_weight = 1 - ooc_weight`` by
        convention; both are normalised before blending.
    tourney_weight:
        Weight given to the tournament representation-density signal.
    z_scale:
        Divisor applied to the z-score before passing it through tanh.
        Larger values compress extreme nudges; smaller values amplify them.
        At ``z_scale=2.0``, a conference 2 standard deviations above the
        mean receives ``tanh(1) ≈ 0.76 * max_delta``.
    min_ooc_games:
        Minimum number of OOC games a conference must have played in the
        prior season for its OOC win rate to be used. Conferences below
        this threshold fall back to the tourney signal only (or base_elo
        if both signals are unavailable).
    """

    def __init__(
        self,
        base_elo: float = 1200.0,
        max_delta: float = 150.0,
        ooc_weight: float = 0.6,
        tourney_weight: float = 0.4,
        z_scale: float = 2.0,
        min_ooc_games: int = 10,
    ) -> None:
        self.base_elo = base_elo
        self.max_delta = max_delta
        self.ooc_weight = ooc_weight
        self.tourney_weight = tourney_weight
        self.z_scale = z_scale
        self.min_ooc_games = min_ooc_games

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_conference_strengths(
        self,
        prior_season: int,
        reg_results: pd.DataFrame,
        team_conferences: pd.DataFrame,
        tourney_seeds: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute per-conference strength scores for *prior_season*.

        Parameters
        ----------
        prior_season:
            The season whose results are used to estimate conference strength
            (typically ``target_season - 1``).
        reg_results:
            All-seasons regular-season compact results for one gender
            (e.g. ``MarchMadnessDataClass.m_reg_compact``).
        team_conferences:
            All-seasons team-to-conference mapping for the same gender
            (e.g. ``MarchMadnessDataClass.m_team_conferences``).
        tourney_seeds:
            All-seasons NCAA tournament seeds for the same gender
            (e.g. ``MarchMadnessDataClass.m_tourney_seeds``).

        Returns
        -------
        pd.DataFrame
            One row per conference that appears in *prior_season*, with columns:

            - ``ConfAbbrev``
            - ``ooc_games`` — total OOC games played (wins + losses)
            - ``ooc_win_rate`` — fraction of OOC games won (NaN if below threshold)
            - ``conf_teams`` — number of teams in the conference
            - ``tourney_teams`` — number of teams that made the tournament
            - ``tourney_rep_rate`` — tourney_teams / conf_teams
            - ``composite_score`` — blended, min-max normalised signal in [0, 1]
            - ``elo_nudge`` — ELO adjustment in [-max_delta, +max_delta]
        """
        ooc_stats = self._compute_ooc_win_rates(
            prior_season, reg_results, team_conferences
        )
        tourney_stats = self._compute_tourney_rep_rates(
            prior_season, team_conferences, tourney_seeds
        )

        strengths = ooc_stats.merge(tourney_stats, on="ConfAbbrev", how="outer")

        composite = self._blend_signals(strengths)
        strengths["composite_score"] = composite
        strengths["elo_nudge"] = self._composite_to_nudge(composite)

        logger.debug(
            "Conference strength computed for prior_season=%d: %d conferences",
            prior_season,
            len(strengths),
        )
        return strengths.reset_index(drop=True)

    def get_initial_elos(
        self,
        season: int,
        reg_results: pd.DataFrame,
        team_conferences: pd.DataFrame,
        tourney_seeds: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return the initial ELO rating for every team active in *season*.

        Parameters
        ----------
        season:
            The target season for which initial ELOs are needed.
        reg_results:
            All-seasons regular-season compact results for one gender.
        team_conferences:
            All-seasons team-to-conference mapping for the same gender.
        tourney_seeds:
            All-seasons NCAA tournament seeds for the same gender.

        Returns
        -------
        pd.DataFrame
            One row per team present in *season*'s ``team_conferences`` data,
            with columns ``TeamID``, ``ConfAbbrev``, and ``initial_elo``.
            Teams with no matching prior-season conference data receive
            ``base_elo`` with no nudge.
        """
        prior_season = season - 1
        current_teams = team_conferences[team_conferences["Season"] == season][
            ["TeamID", "ConfAbbrev"]
        ].copy()

        if current_teams.empty:
            logger.warning(
                "No teams found for season=%d; returning empty DataFrame.", season
            )
            return pd.DataFrame(columns=["TeamID", "ConfAbbrev", "initial_elo"])

        # Check whether prior-season data exists at all
        prior_reg = reg_results[reg_results["Season"] == prior_season]
        if prior_reg.empty:
            logger.info(
                "No prior-season (%d) data available; assigning base_elo=%.0f to all teams.",
                prior_season,
                self.base_elo,
            )
            current_teams["initial_elo"] = self.base_elo
            return current_teams.reset_index(drop=True)

        strengths = self.compute_conference_strengths(
            prior_season=prior_season,
            reg_results=reg_results,
            team_conferences=team_conferences,
            tourney_seeds=tourney_seeds,
        )
        nudge_map = strengths.set_index("ConfAbbrev")["elo_nudge"]

        current_teams["initial_elo"] = self.base_elo + current_teams["ConfAbbrev"].map(
            nudge_map
        ).fillna(0.0)

        n_no_nudge = current_teams["ConfAbbrev"].map(nudge_map).isna().sum()
        if n_no_nudge:
            logger.debug(
                "%d team(s) in season=%d received no conference nudge (independents or "
                "conferences with insufficient prior data); assigned base_elo=%.0f.",
                n_no_nudge,
                season,
                self.base_elo,
            )

        logger.info(
            "Initial ELOs assigned for season=%d: %d teams, "
            "nudge range=[%.1f, %.1f], mean=%.1f.",
            season,
            len(current_teams),
            current_teams["initial_elo"].min() - self.base_elo,
            current_teams["initial_elo"].max() - self.base_elo,
            current_teams["initial_elo"].mean(),
        )
        return current_teams.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_ooc_win_rates(
        self,
        prior_season: int,
        reg_results: pd.DataFrame,
        team_conferences: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return a DataFrame with OOC game counts and win rates per conference."""
        season_conf = team_conferences[
            team_conferences["Season"] == prior_season
        ].set_index("TeamID")["ConfAbbrev"]

        games = reg_results[reg_results["Season"] == prior_season].copy()
        games["WConf"] = games["WTeamID"].map(season_conf)
        games["LConf"] = games["LTeamID"].map(season_conf)

        # Drop games where either team has no conference mapping
        games = games.dropna(subset=["WConf", "LConf"])
        ooc = games[games["WConf"] != games["LConf"]]

        wins = ooc.groupby("WConf").size().rename("ooc_wins")
        losses = ooc.groupby("LConf").size().rename("ooc_losses")

        stats = (
            pd.DataFrame({"ooc_wins": wins, "ooc_losses": losses})
            .fillna(0)
            .reset_index()
        )
        stats = stats.rename(columns={"index": "ConfAbbrev", "WConf": "ConfAbbrev"})

        # The groupby index name depends on the column name used — normalise it
        if "WConf" in stats.columns:
            stats = stats.rename(columns={"WConf": "ConfAbbrev"})

        stats["ooc_games"] = stats["ooc_wins"] + stats["ooc_losses"]
        # Suppress OOC signal for conferences with too few cross-conference games
        mask_sufficient = stats["ooc_games"] >= self.min_ooc_games
        stats["ooc_win_rate"] = np.where(
            mask_sufficient,
            stats["ooc_wins"] / stats["ooc_games"],
            np.nan,
        )
        return stats[["ConfAbbrev", "ooc_games", "ooc_win_rate"]]

    def _compute_tourney_rep_rates(
        self,
        prior_season: int,
        team_conferences: pd.DataFrame,
        tourney_seeds: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return a DataFrame with tourney representation rates per conference."""
        season_conf = team_conferences[team_conferences["Season"] == prior_season][
            ["TeamID", "ConfAbbrev"]
        ]
        conf_sizes = season_conf.groupby("ConfAbbrev").size().rename("conf_teams")

        seeds = tourney_seeds[tourney_seeds["Season"] == prior_season][
            ["TeamID"]
        ].copy()
        seeds = seeds.merge(season_conf, on="TeamID", how="left")
        tourney_counts = seeds.groupby("ConfAbbrev").size().rename("tourney_teams")

        stats = pd.DataFrame(
            {"conf_teams": conf_sizes, "tourney_teams": tourney_counts}
        ).fillna(0)
        stats["tourney_teams"] = stats["tourney_teams"].astype(int)
        stats["tourney_rep_rate"] = stats["tourney_teams"] / stats["conf_teams"]
        return stats.reset_index()[
            ["ConfAbbrev", "conf_teams", "tourney_teams", "tourney_rep_rate"]
        ]

    def _blend_signals(self, strengths: pd.DataFrame) -> pd.Series:
        """Blend OOC and tourney signals into a single composite score in [0, 1]."""
        ooc = strengths["ooc_win_rate"].copy()
        tourney = strengths["tourney_rep_rate"].copy()

        ooc_norm = _minmax_normalize(ooc)
        tourney_norm = _minmax_normalize(tourney)

        # Where OOC signal is missing (NaN), fall back to tourney signal only.
        # Where both are present, blend with configured weights.
        has_ooc = ooc_norm.notna()
        has_tourney = tourney_norm.notna()

        composite = pd.Series(np.nan, index=strengths.index)
        both = has_ooc & has_tourney
        ooc_only = has_ooc & ~has_tourney
        tourney_only = ~has_ooc & has_tourney

        composite[both] = (
            self.ooc_weight * ooc_norm[both] + self.tourney_weight * tourney_norm[both]
        )
        composite[ooc_only] = ooc_norm[ooc_only]
        composite[tourney_only] = tourney_norm[tourney_only]

        return composite

    def _composite_to_nudge(self, composite: pd.Series) -> pd.Series:
        """Map a composite signal in [0, 1] to an ELO nudge via z-score + tanh."""
        valid = composite.dropna()
        if len(valid) < 2:
            # Degenerate case: not enough data to compute z-score → no nudge
            return pd.Series(0.0, index=composite.index)

        mean = valid.mean()
        std = valid.std(ddof=1)
        if std == 0.0:
            return pd.Series(0.0, index=composite.index)

        z = (composite - mean) / std
        nudge = self.max_delta * np.tanh(z / self.z_scale)
        # Conferences with no composite signal get zero nudge
        nudge = nudge.where(composite.notna(), other=0.0)
        return nudge


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _minmax_normalize(series: pd.Series) -> pd.Series:
    """Normalise a series to [0, 1] using its observed min and max, ignoring NaN."""
    lo = series.min()
    hi = series.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(np.nan, index=series.index)
    return (series - lo) / (hi - lo)
