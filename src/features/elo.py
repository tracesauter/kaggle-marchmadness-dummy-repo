"""
elo.py — ELO feature engineering for March Madness 2026.

This module provides:
  - ConferenceEloSeeder: seeds per-team initial ELO ratings at the start of a
    season using prior-season conference strength signals, so that in-season ELO
    updates converge faster on meaningful ratings.
  - SeasonEloCalculator: computes per-team ELO ratings over a regular season
    using a two-pass sequential algorithm with multiple K-factors in parallel.
  - compute_season_elo: convenience function that chains ConferenceEloSeeder →
    SeasonEloCalculator for a given season and gender.

Conference strength is computed independently for men's and women's data
(the caller passes the appropriate gender-specific DataFrames). Men's TeamIDs
(1000-1999) and women's TeamIDs (3000-3999) never mix.

Usage:
    from src.features.elo import ConferenceEloSeeder, SeasonEloCalculator
    from src.features.elo import compute_season_elo

    # Standalone — when you already have the DataFrames:
    seeder = ConferenceEloSeeder()
    initial_elos = seeder.get_initial_elos(
        season=2024,
        reg_results=data.m_reg_compact,
        team_conferences=data.m_team_conferences,
        tourney_seeds=data.m_tourney_seeds,
    )
    calc = SeasonEloCalculator()
    calc.calculate(season=2024, initial_elos=initial_elos, games=reg_games)
    terminal = calc.get_terminal_ratings()   # DataFrame: TeamID, elo_k15, elo_k25, elo_k35

    # Convenience pipeline — passes MarchMadnessData directly:
    calc, terminal = compute_season_elo(season=2024, gender="M", data=loader)
"""

from __future__ import annotations

import bisect
import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ConferenceEloSeeder
# ---------------------------------------------------------------------------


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
# SeasonEloCalculator
# ---------------------------------------------------------------------------


class SeasonEloCalculator:
    """Computes per-team ELO ratings over a regular season using a two-pass algorithm.

    The two-pass approach corrects for early-season calibration problems that arise
    when all teams within a conference start with identical ratings: opponents' ratings
    are uninformative in Pass 1, so early-game updates are poorly sized.  Pass 2
    re-processes the same games with well-calibrated starting ratings (Pass 1 terminal
    values), producing accurate updates from the very first game.

    - **Pass 1**: Initialize from ``ConferenceEloSeeder`` output; process all
      regular-season games chronologically; store terminal ratings.
    - **Pass 2**: Re-initialize from Pass 1 terminal ratings; process the same games
      in the same chronological order; terminal ratings are the final output.

    Multiple K-factors are run in independent parallel trajectories so the downstream
    model can learn which timescale of responsiveness is most informative.

    Snapshot storage (final pass only) enables rolling-feature construction: for a
    game on DayNum D, call ``get_elo(team_id, D-1, k)`` to retrieve the pre-game
    rating.

    Parameters
    ----------
    k_factors:
        List of K-factor values. Each defines an independent ELO trajectory.
        Defaults to ``[15.0, 25.0, 35.0]``.
    home_advantage:
        ELO points added to the home team's rating **for expected-score
        calculation only** — not added to the stored rating.  Defaults to 40.0.
    n_passes:
        Number of sequential forward passes over the season. Defaults to 2.
    """

    DEFAULT_K_FACTORS: list[float] = [15.0, 25.0, 35.0]
    # Day stored for each team's initial rating before any games are played.
    _SENTINEL_DAY: int = -1

    def __init__(
        self,
        k_factors: list[float] | None = None,
        home_advantage: float = 40.0,
        n_passes: int = 2,
    ) -> None:
        self.k_factors: list[float] = (
            k_factors if k_factors is not None else list(self.DEFAULT_K_FACTORS)
        )
        self.home_advantage = home_advantage
        self.n_passes = n_passes

        # {k: {team_id: (sorted_days, ratings)}} — final-pass snapshot storage.
        # days and ratings are parallel lists ordered by ascending DayNum.
        self._snapshots: dict[float, dict[int, tuple[list[int], list[float]]]] = {}
        # {k: {team_id: rating}} — terminal ratings after the final pass.
        self._terminal: dict[float, dict[int, float]] = {}
        self._season: int | None = None
        self._fallback_elo: float = 1200.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def calculate(
        self,
        season: int,
        initial_elos: pd.DataFrame,
        games: pd.DataFrame,
    ) -> None:
        """Run the n-pass ELO calculation for one season.

        Parameters
        ----------
        season:
            The season identifier (used only for logging).
        initial_elos:
            DataFrame with columns ``TeamID`` and ``initial_elo``
            (as returned by ``ConferenceEloSeeder.get_initial_elos``).
        games:
            Regular-season compact results for this season (DayNum ≤ 132).
            Required columns: ``DayNum``, ``WTeamID``, ``LTeamID``, ``WLoc``.
        """
        self._season = season
        self._snapshots = {}
        self._terminal = {}

        init_map: dict[int, float] = {
            int(tid): float(elo)
            for tid, elo in zip(initial_elos["TeamID"], initial_elos["initial_elo"])
        }
        if init_map:
            self._fallback_elo = float(np.mean(list(init_map.values())))

        sorted_games = (
            games[["DayNum", "WTeamID", "LTeamID", "WLoc"]]
            .sort_values(["DayNum", "WTeamID", "LTeamID"])
            .reset_index(drop=True)
        )
        # Pre-group by day for efficient iteration; preserves chronological order.
        day_groups: list[tuple[int, pd.DataFrame]] = [
            (int(day), grp.reset_index(drop=True))
            for day, grp in sorted_games.groupby("DayNum", sort=True)
        ]

        # Multi-pass: each pass seeds from the previous pass's terminal ratings.
        current: dict[float, dict[int, float]] = {
            k: dict(init_map) for k in self.k_factors
        }
        for pass_idx in range(self.n_passes):
            is_final = pass_idx == self.n_passes - 1
            if is_final:
                # Seed snapshots with the final pass's initial ratings at sentinel day.
                self._snapshots = self._init_snapshots(current)
            current = self._run_pass(
                start_ratings=current,
                day_groups=day_groups,
                record_snapshots=is_final,
            )

        self._terminal = current

        logger.info(
            "SeasonEloCalculator: season=%d, passes=%d, k_factors=%s, "
            "teams=%d, games=%d",
            season,
            self.n_passes,
            self.k_factors,
            len(init_map),
            len(sorted_games),
        )

    def get_elo(self, team_id: int, day_num: int, k_factor: float) -> float:
        """Return the team's ELO rating as of *day_num* (after all games on that day).

        For pre-game features for a game on DayNum D, pass ``day_num=D-1``.
        Pass ``day_num=-1`` (the sentinel) to retrieve the rating at the start of the
        final pass (Pass 1 terminal ratings when ``n_passes=2``).

        Parameters
        ----------
        team_id:
            Integer team identifier.
        day_num:
            Day whose end-of-day snapshot to retrieve.  ``-1`` returns the
            initial rating for the final pass.
        k_factor:
            Must be one of the K-factors specified at construction time.
        """
        self._require_calculated()
        k = float(k_factor)
        if k not in self._snapshots:
            raise ValueError(f"k_factor={k} not in computed k_factors={self.k_factors}")

        team_snaps = self._snapshots[k].get(team_id)
        if team_snaps is None:
            logger.warning(
                "team_id=%d not in snapshots for k=%g; returning fallback.", team_id, k
            )
            return self._fallback_elo

        days_list, ratings_list = team_snaps
        idx = bisect.bisect_right(days_list, day_num) - 1
        if idx < 0:
            raise ValueError(
                f"No snapshot for team_id={team_id} at day_num<={day_num} "
                f"(earliest recorded day: {days_list[0]})"
            )
        return ratings_list[idx]

    def get_terminal_ratings(self) -> pd.DataFrame:
        """Return final ELO ratings for all teams, one column per K-factor.

        Returns
        -------
        pd.DataFrame
            Columns: ``TeamID``, ``elo_k{int(k)}`` for each K in ascending order.
        """
        self._require_calculated()
        all_teams = sorted({tid for k_map in self._terminal.values() for tid in k_map})
        data: dict[str, list] = {"TeamID": all_teams}
        for k in sorted(self.k_factors):
            col = f"elo_k{int(k)}"
            data[col] = [self._terminal[k].get(tid, np.nan) for tid in all_teams]
        return pd.DataFrame(data)

    def get_elo_features_for_game(
        self,
        team_a: int,
        team_b: int,
        day_num: int,
    ) -> dict[str, float]:
        """Return pre-game ELO features for a matchup on *day_num*.

        Uses ratings as of ``day_num - 1`` (strictly before the game is played).
        Column names follow the naming conventions in ``data_strategy.txt``.

        Parameters
        ----------
        team_a:
            Focal team ID.
        team_b:
            Opponent team ID.
        day_num:
            The game's DayNum.  Pre-game ratings are as of ``day_num - 1``.

        Returns
        -------
        dict with keys (one set per K-factor):
            - ``team_elo_k{k}``     — focal team's pre-game ELO
            - ``opp_elo_k{k}``      — opponent's pre-game ELO
            - ``elo_diff_k{k}``     — focal minus opponent ELO
            - ``elo_win_prob_k{k}`` — implied P(team_a beats team_b)
        """
        self._require_calculated()
        pre_day = day_num - 1
        features: dict[str, float] = {}

        for k in self.k_factors:
            k_tag = f"k{int(k)}"
            elo_a = self.get_elo(team_a, pre_day, k)
            elo_b = self.get_elo(team_b, pre_day, k)
            diff = elo_a - elo_b
            win_prob_a = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

            features[f"team_elo_{k_tag}"] = elo_a
            features[f"opp_elo_{k_tag}"] = elo_b
            features[f"elo_diff_{k_tag}"] = diff
            features[f"elo_win_prob_{k_tag}"] = win_prob_a

        return features

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_snapshots(
        self,
        start_ratings: dict[float, dict[int, float]],
    ) -> dict[float, dict[int, tuple[list[int], list[float]]]]:
        """Initialise snapshot storage, seeding every team at the sentinel day."""
        snaps: dict[float, dict[int, tuple[list[int], list[float]]]] = {}
        for k, ratings in start_ratings.items():
            snaps[k] = {}
            for team_id, rating in ratings.items():
                snaps[k][team_id] = ([self._SENTINEL_DAY], [rating])
        return snaps

    def _run_pass(
        self,
        start_ratings: dict[float, dict[int, float]],
        day_groups: list[tuple[int, pd.DataFrame]],
        record_snapshots: bool,
    ) -> dict[float, dict[int, float]]:
        """Process all games in chronological order; return terminal ratings."""
        current = {k: dict(v) for k, v in start_ratings.items()}

        for day_num, day_df in day_groups:
            for row in day_df.itertuples(index=False):
                self._apply_game_update(
                    current=current,
                    w_team=int(row.WTeamID),
                    l_team=int(row.LTeamID),
                    w_loc=str(row.WLoc),
                )
            if record_snapshots:
                self._record_day_snapshots(current, day_df, day_num, start_ratings)

        return current

    def _apply_game_update(
        self,
        current: dict[float, dict[int, float]],
        w_team: int,
        l_team: int,
        w_loc: str,
    ) -> None:
        """Apply a single ELO game update across all K-factors in place.

        The home-court advantage is added to the home team's effective rating
        **only** for computing the expected score; the stored rating is unchanged
        before and after this adjustment.
        """
        for k in self.k_factors:
            r_w = current[k].get(w_team, self._fallback_elo)
            r_l = current[k].get(l_team, self._fallback_elo)

            # Effective ratings for expected-score calculation only.
            r_w_eff = r_w + (self.home_advantage if w_loc == "H" else 0.0)
            r_l_eff = r_l + (self.home_advantage if w_loc == "A" else 0.0)

            # Expected score for the winning team.
            e_w = 1.0 / (1.0 + 10.0 ** ((r_l_eff - r_w_eff) / 400.0))

            # Zero-sum update: winner gains exactly what loser loses.
            delta = k * (1.0 - e_w)
            current[k][w_team] = r_w + delta
            current[k][l_team] = r_l - delta

    def _record_day_snapshots(
        self,
        current: dict[float, dict[int, float]],
        day_df: pd.DataFrame,
        day_num: int,
        initial_ratings: dict[float, dict[int, float]],
    ) -> None:
        """Append post-day ratings to snapshot storage for all teams that played.

        ``initial_ratings`` is the start-of-pass ratings dict — the same object
        passed as ``start_ratings`` to ``_run_pass``.  When a team is absent from
        ``_snapshots`` (i.e., it was not in ``initial_elos`` and has not been seen
        before this day), the sentinel-day entry is seeded from ``initial_ratings``
        rather than the static fallback.  This ensures that, for ``n_passes > 1``,
        teams absent from ``initial_elos`` still benefit from the two-pass
        correction: their sentinel reflects the previous pass's terminal rating
        rather than the original fallback.
        """
        teams_today: set[int] = set()
        for row in day_df.itertuples(index=False):
            teams_today.add(int(row.WTeamID))
            teams_today.add(int(row.LTeamID))

        for tid in teams_today:
            for k in self.k_factors:
                if tid not in self._snapshots[k]:
                    # Team absent from initial_elos; seed sentinel with this
                    # pass's starting rating.  For n_passes=1 this is the global
                    # fallback; for n_passes=2 this is the pass-1 terminal value,
                    # so pass-2 benefits from the two-pass correction even for
                    # teams that weren't seeded by ConferenceEloSeeder.
                    sentinel = initial_ratings[k].get(tid, self._fallback_elo)
                    self._snapshots[k][tid] = ([self._SENTINEL_DAY], [sentinel])
                days_list, ratings_list = self._snapshots[k][tid]
                days_list.append(day_num)
                ratings_list.append(current[k].get(tid, self._fallback_elo))

    def _require_calculated(self) -> None:
        if not self._snapshots and not self._terminal:
            raise RuntimeError(
                "No results available. Call calculate() before accessing results."
            )


# ---------------------------------------------------------------------------
# Convenience pipeline
# ---------------------------------------------------------------------------


def compute_season_elo(
    season: int,
    gender: str,
    data: MarchMadnessData,
    seeder: ConferenceEloSeeder | None = None,
    calculator: SeasonEloCalculator | None = None,
) -> tuple[SeasonEloCalculator, pd.DataFrame]:
    """Chain ConferenceEloSeeder → SeasonEloCalculator for a given season.

    Parameters
    ----------
    season:
        Target season (e.g., 2024).
    gender:
        ``'M'`` for men's data, ``'W'`` for women's data.
    data:
        Loaded ``MarchMadnessData`` instance (``load_all_data()`` must have
        been called; validation is optional).
    seeder:
        Optional ``ConferenceEloSeeder`` instance. A default instance is
        created if not provided.
    calculator:
        Optional ``SeasonEloCalculator`` instance. A default instance is
        created if not provided.

    Returns
    -------
    tuple[SeasonEloCalculator, pd.DataFrame]
        The calculator (retains snapshots for rolling-feature lookups) and
        the terminal ratings DataFrame with columns
        ``TeamID``, ``elo_k{k}`` for each K.
    """
    if seeder is None:
        seeder = ConferenceEloSeeder()
    if calculator is None:
        calculator = SeasonEloCalculator()

    d = data.march_madness_data
    if d is None:
        raise RuntimeError(
            "Data not loaded. Call MarchMadnessData.load_all_data() first."
        )

    if gender == "M":
        reg_results = d.m_reg_compact
        team_conferences = d.m_team_conferences
        tourney_seeds = d.m_tourney_seeds
    elif gender == "W":
        reg_results = d.w_reg_compact
        team_conferences = d.w_team_conferences
        tourney_seeds = d.w_tourney_seeds
    else:
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    initial_elos = seeder.get_initial_elos(
        season=season,
        reg_results=reg_results,
        team_conferences=team_conferences,
        tourney_seeds=tourney_seeds,
    )

    season_games = reg_results[
        (reg_results["Season"] == season) & (reg_results["DayNum"] <= 132)
    ].copy()

    calculator.calculate(season=season, initial_elos=initial_elos, games=season_games)

    return calculator, calculator.get_terminal_ratings()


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


# ---------------------------------------------------------------------------
# Entry point — end-to-end demo and sanity checks
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    # Avoid circular import at module level; safe here since this is __main__.
    from src.data_loading import MarchMadnessData as _MarchMadnessData

    loader = _MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()
    d = loader.march_madness_data

    SEASON = 2024
    GENDER = "M"

    print(f"\n{'=' * 60}")
    print(f"  ELO Pipeline Demo — {GENDER} {SEASON}")
    print(f"{'=' * 60}")

    seeder = ConferenceEloSeeder()
    two_pass_calc = SeasonEloCalculator()
    two_pass_calc, terminal = compute_season_elo(
        season=SEASON,
        gender=GENDER,
        data=loader,
        seeder=seeder,
        calculator=two_pass_calc,
    )

    print(f"\nTerminal ratings for {len(terminal)} teams:\n")
    for k in two_pass_calc.k_factors:
        col = f"elo_k{int(k)}"
        s = terminal[col]
        print(
            f"  K={int(k):>2}: mean={s.mean():.1f}  std={s.std():.1f}"
            f"  min={s.min():.1f}  max={s.max():.1f}"
        )

    print("\nTop 5 teams by ELO (K=25):")
    elo_cols = [f"elo_k{int(k)}" for k in sorted(two_pass_calc.k_factors)]
    top5 = terminal.nlargest(5, "elo_k25")[["TeamID"] + elo_cols]
    print(top5.to_string(index=False))

    print("\nBottom 5 teams by ELO (K=25):")
    bot5 = terminal.nsmallest(5, "elo_k25")[["TeamID"] + elo_cols]
    print(bot5.to_string(index=False))

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("  Sanity Checks")
    print(f"{'=' * 60}\n")
    counts = [0, 0]  # [passed, failed]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        if condition:
            counts[0] += 1
        else:
            counts[1] += 1

    # 1. No NaN terminal ratings.
    for k in two_pass_calc.k_factors:
        col = f"elo_k{int(k)}"
        _check(
            f"No NaN ratings (K={int(k)})",
            not terminal[col].isna().any(),
        )

    # 2. Reasonable spread — std well above zero.
    for k in two_pass_calc.k_factors:
        col = f"elo_k{int(k)}"
        std_val = terminal[col].std()
        _check(
            f"Reasonable spread (K={int(k)})",
            std_val > 10.0,
            f"std={std_val:.1f}",
        )

    # 3. Two-pass ratings differ from single-pass ratings.
    single_pass_calc = SeasonEloCalculator(n_passes=1)
    _, terminal_1p = compute_season_elo(
        season=SEASON,
        gender=GENDER,
        data=loader,
        seeder=ConferenceEloSeeder(),
        calculator=single_pass_calc,
    )
    merged = terminal.merge(terminal_1p, on="TeamID", suffixes=("_2p", "_1p"))
    for k in two_pass_calc.k_factors:
        diff = (merged[f"elo_k{int(k)}_2p"] - merged[f"elo_k{int(k)}_1p"]).abs()
        n_diff = (diff > 0.01).sum()
        _check(
            f"Two-pass differs from single-pass (K={int(k)})",
            n_diff > 0,
            f"{n_diff}/{len(merged)} teams differ",
        )

    # 4. Mean rating approximately preserved (ELO is zero-sum).
    initial_elos = seeder.get_initial_elos(
        season=SEASON,
        reg_results=d.m_reg_compact,
        team_conferences=d.m_team_conferences,
        tourney_seeds=d.m_tourney_seeds,
    )
    init_mean = float(initial_elos["initial_elo"].mean())
    for k in two_pass_calc.k_factors:
        col = f"elo_k{int(k)}"
        final_mean = float(terminal[col].mean())
        delta = abs(final_mean - init_mean)
        _check(
            f"Mean rating approximately preserved (K={int(k)})",
            delta < 50.0,
            f"init={init_mean:.1f}  final={final_mean:.1f}  delta={delta:.1f}",
        )

    # 5. Snapshot at sentinel day (-1) returns a valid (non-NaN, positive) rating.
    first_team_id = int(initial_elos["TeamID"].iloc[0])
    for k in two_pass_calc.k_factors:
        snap = two_pass_calc.get_elo(first_team_id, -1, k)
        _check(
            f"Sentinel-day snapshot is valid (K={int(k)})",
            not np.isnan(snap) and snap > 0,
            f"team_id={first_team_id}  snap={snap:.1f}",
        )

    # 6. Snapshot at DayNum=0 equals sentinel-day snapshot when no day-0 games exist.
    season_games = d.m_reg_compact[
        (d.m_reg_compact["Season"] == SEASON) & (d.m_reg_compact["DayNum"] <= 132)
    ]
    has_day0_games = (season_games["DayNum"] == 0).any()
    if not has_day0_games:
        for k in two_pass_calc.k_factors:
            snap_sentinel = two_pass_calc.get_elo(first_team_id, -1, k)
            snap_day0 = two_pass_calc.get_elo(first_team_id, 0, k)
            _check(
                f"Day-0 snapshot == sentinel snapshot when no day-0 games (K={int(k)})",
                abs(snap_day0 - snap_sentinel) < 1e-9,
                f"sentinel={snap_sentinel:.4f}  day0={snap_day0:.4f}",
            )
    else:
        print(f"  [SKIP] Day-0 snapshot check — day-0 games exist in {SEASON}.")

    # 7. get_elo_features_for_game returns expected keys.
    sample_game = season_games.iloc[0]
    sample_day = int(sample_game["DayNum"])
    sample_a = int(sample_game["WTeamID"])
    sample_b = int(sample_game["LTeamID"])
    features = two_pass_calc.get_elo_features_for_game(sample_a, sample_b, sample_day)
    expected_keys = {
        f"{prefix}_k{int(k)}"
        for prefix in ("team_elo", "opp_elo", "elo_diff", "elo_win_prob")
        for k in two_pass_calc.k_factors
    }
    _check(
        "get_elo_features_for_game returns all expected keys",
        expected_keys == set(features.keys()),
    )
    win_probs = [features[f"elo_win_prob_k{int(k)}"] for k in two_pass_calc.k_factors]
    _check(
        "Win probabilities are in (0, 1)",
        all(0.0 < p < 1.0 for p in win_probs),
        f"probs={[f'{p:.3f}' for p in win_probs]}",
    )

    passed, failed = counts
    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}\n")

    sys.exit(0 if failed == 0 else 1)
