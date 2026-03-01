"""
data_loading.py — Foundation data loader for March Madness 2026 Kaggle competition.

Loads all CSVs with typed schemas, validates integrity, and exposes a single
MarchMadnessData class that every other module imports from.

Usage:
    from src.data_loading import MarchMadnessData
    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent.parent / "data"

# ---------------------------------------------------------------------------
# Dtype schemas
# ---------------------------------------------------------------------------

_COMPACT_RESULTS_DTYPES: dict[str, str] = {
    "Season": "int16",
    "DayNum": "int16",
    "WTeamID": "int32",
    "WScore": "int16",
    "LTeamID": "int32",
    "LScore": "int16",
    "WLoc": "category",
    "NumOT": "int8",
}

_BOX_SCORE_DTYPES: dict[str, str] = {
    "WFGM": "int16",
    "WFGA": "int16",
    "WFGM3": "int16",
    "WFGA3": "int16",
    "WFTM": "int16",
    "WFTA": "int16",
    "WOR": "int16",
    "WDR": "int16",
    "WAst": "int16",
    "WTO": "int16",
    "WStl": "int16",
    "WBlk": "int16",
    "WPF": "int16",
    "LFGM": "int16",
    "LFGA": "int16",
    "LFGM3": "int16",
    "LFGA3": "int16",
    "LFTM": "int16",
    "LFTA": "int16",
    "LOR": "int16",
    "LDR": "int16",
    "LAst": "int16",
    "LTO": "int16",
    "LStl": "int16",
    "LBlk": "int16",
    "LPF": "int16",
}

_DETAILED_RESULTS_DTYPES: dict[str, str] = {
    **_COMPACT_RESULTS_DTYPES,
    **_BOX_SCORE_DTYPES,
}

_FILE_DTYPES: dict[str, dict[str, str]] = {
    "Cities": {"CityID": "int32", "City": "str", "State": "str"},
    "Conferences": {"ConfAbbrev": "str", "Description": "str"},
    # Seasons
    "MSeasons": {"Season": "int16"},
    "WSeasons": {"Season": "int16"},
    # Teams
    "MTeams": {"TeamID": "int32", "FirstD1Season": "int16", "LastD1Season": "int16"},
    "WTeams": {"TeamID": "int32"},
    "MTeamSpellings": {"TeamID": "int32"},
    "WTeamSpellings": {"TeamID": "int32"},
    # Regular season results
    "MRegularSeasonCompactResults": _COMPACT_RESULTS_DTYPES,
    "WRegularSeasonCompactResults": _COMPACT_RESULTS_DTYPES,
    "MRegularSeasonDetailedResults": _DETAILED_RESULTS_DTYPES,
    "WRegularSeasonDetailedResults": _DETAILED_RESULTS_DTYPES,
    # Tournament results
    "MNCAATourneyCompactResults": _COMPACT_RESULTS_DTYPES,
    "WNCAATourneyCompactResults": _COMPACT_RESULTS_DTYPES,
    "MNCAATourneyDetailedResults": _DETAILED_RESULTS_DTYPES,
    "WNCAATourneyDetailedResults": _DETAILED_RESULTS_DTYPES,
    # Seeds and bracket
    "MNCAATourneySeeds": {"Season": "int16", "TeamID": "int32"},
    "WNCAATourneySeeds": {"Season": "int16", "TeamID": "int32"},
    "MNCAATourneySlots": {"Season": "int16"},
    "WNCAATourneySlots": {"Season": "int16"},
    "MNCAATourneySeedRoundSlots": {
        "GameRound": "int8",
        "EarlyDayNum": "int16",
        "LateDayNum": "int16",
    },
    # Team / conference metadata
    "MTeamConferences": {"Season": "int16", "TeamID": "int32"},
    "WTeamConferences": {"Season": "int16", "TeamID": "int32"},
    "MTeamCoaches": {
        "Season": "int16",
        "TeamID": "int32",
        "FirstDayNum": "int16",
        "LastDayNum": "int16",
    },
    # Conference tournament games
    "MConferenceTourneyGames": {
        "Season": "int16",
        "DayNum": "int16",
        "WTeamID": "int32",
        "LTeamID": "int32",
    },
    "WConferenceTourneyGames": {
        "Season": "int16",
        "DayNum": "int16",
        "WTeamID": "int32",
        "LTeamID": "int32",
    },
    # Secondary tournaments
    "MSecondaryTourneyCompactResults": {**_COMPACT_RESULTS_DTYPES},
    "WSecondaryTourneyCompactResults": {**_COMPACT_RESULTS_DTYPES},
    "MSecondaryTourneyTeams": {"Season": "int16", "TeamID": "int32"},
    "WSecondaryTourneyTeams": {"Season": "int16", "TeamID": "int32"},
    # Game cities
    "MGameCities": {
        "Season": "int16",
        "DayNum": "int16",
        "WTeamID": "int32",
        "LTeamID": "int32",
        "CityID": "int32",
    },
    "WGameCities": {
        "Season": "int16",
        "DayNum": "int16",
        "WTeamID": "int32",
        "LTeamID": "int32",
        "CityID": "int32",
    },
    # Massey ordinals
    "MMasseyOrdinals": {
        "Season": "int16",
        "RankingDayNum": "int16",
        "TeamID": "int32",
        "OrdinalRank": "int32",
    },
    # Submissions
    "SampleSubmissionStage1": {"Pred": "float32"},
    "SampleSubmissionStage2": {"Pred": "float32"},
}

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


class DataValidationError(Exception):
    """Raised when a data integrity check fails."""


@dataclass
class MarchMadnessDataClass:
    """Container for all loaded CSV data, split by gender where applicable."""

    # Reference
    cities: pd.DataFrame = field(default_factory=pd.DataFrame)
    conferences: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Seasons
    m_seasons: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_seasons: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Teams
    m_teams: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_teams: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_team_spellings: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_team_spellings: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Regular season results
    m_reg_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_reg_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_reg_detailed: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_reg_detailed: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Tournament results
    m_tourney_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_tourney_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_tourney_detailed: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_tourney_detailed: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Seeds & bracket structure
    m_tourney_seeds: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_tourney_seeds: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_tourney_slots: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_tourney_slots: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_seed_round_slots: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Team/conference metadata
    m_team_conferences: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_team_conferences: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_team_coaches: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Conference tournament games
    m_conf_tourney_games: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_conf_tourney_games: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Secondary tournaments
    m_secondary_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_secondary_compact: pd.DataFrame = field(default_factory=pd.DataFrame)
    m_secondary_teams: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_secondary_teams: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Game cities
    m_game_cities: pd.DataFrame = field(default_factory=pd.DataFrame)
    w_game_cities: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Massey ordinals
    m_massey_ordinals: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Submission templates
    sample_sub_stage1: pd.DataFrame = field(default_factory=pd.DataFrame)
    sample_sub_stage2: pd.DataFrame = field(default_factory=pd.DataFrame)


class MarchMadnessData:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir: Path = data_dir
        self.march_madness_data: MarchMadnessDataClass | None = None
        self._loaded: bool = False
        self._validated: bool = False
        self._warnings: list[str] = []

    def _check_is_loaded(self) -> None:
        if not self._loaded or (self.march_madness_data is None):
            raise DataValidationError("Data have not been loaded")

    def _check_is_validated(self) -> None:
        self._check_is_loaded()
        if not self._validated:
            raise DataValidationError("Data have not been validated")

    def load_all_data(self) -> MarchMadnessDataClass:
        """
        Load all CSVs.
        """
        logger.info("Loading all data from %s", self.data_dir)

        def _load(name: str) -> pd.DataFrame:
            return _load_csv(name, self.data_dir)

        data = MarchMadnessDataClass(
            # Reference
            cities=_load("Cities"),
            conferences=_load("Conferences"),
            # Seasons
            m_seasons=_load("MSeasons"),
            w_seasons=_load("WSeasons"),
            # Teams
            m_teams=_load("MTeams"),
            w_teams=_load("WTeams"),
            m_team_spellings=_load("MTeamSpellings"),
            w_team_spellings=_load("WTeamSpellings"),
            # Regular season results
            m_reg_compact=_load("MRegularSeasonCompactResults"),
            w_reg_compact=_load("WRegularSeasonCompactResults"),
            m_reg_detailed=_load("MRegularSeasonDetailedResults"),
            w_reg_detailed=_load("WRegularSeasonDetailedResults"),
            # Tournament results
            m_tourney_compact=_load("MNCAATourneyCompactResults"),
            w_tourney_compact=_load("WNCAATourneyCompactResults"),
            m_tourney_detailed=_load("MNCAATourneyDetailedResults"),
            w_tourney_detailed=_load("WNCAATourneyDetailedResults"),
            # Seeds & bracket
            m_tourney_seeds=_load("MNCAATourneySeeds"),
            w_tourney_seeds=_load("WNCAATourneySeeds"),
            m_tourney_slots=_load("MNCAATourneySlots"),
            w_tourney_slots=_load("WNCAATourneySlots"),
            m_seed_round_slots=_load("MNCAATourneySeedRoundSlots"),
            # Team/conference metadata
            m_team_conferences=_load("MTeamConferences"),
            w_team_conferences=_load("WTeamConferences"),
            m_team_coaches=_load("MTeamCoaches"),
            # Conference tournament games
            m_conf_tourney_games=_load("MConferenceTourneyGames"),
            w_conf_tourney_games=_load("WConferenceTourneyGames"),
            # Secondary tournaments
            m_secondary_compact=_load("MSecondaryTourneyCompactResults"),
            w_secondary_compact=_load("WSecondaryTourneyCompactResults"),
            m_secondary_teams=_load("MSecondaryTourneyTeams"),
            w_secondary_teams=_load("WSecondaryTourneyTeams"),
            # Game cities
            m_game_cities=_load("MGameCities"),
            w_game_cities=_load("WGameCities"),
            # Massey ordinals
            m_massey_ordinals=_load("MMasseyOrdinals"),
            # Submission templates
            sample_sub_stage1=_load("SampleSubmissionStage1"),
            sample_sub_stage2=_load("SampleSubmissionStage2"),
        )

        logger.info("All files loaded successfully")
        self.march_madness_data = data
        self._loaded = True

        return data

    def validate_data(self) -> list[str]:
        """
        Run integrity checks across all loaded tables.

        Returns a list of warning strings for non-critical issues; raises
        DataValidationError for critical failures.
        """
        self._check_is_loaded()
        assert self.march_madness_data is not None  # narrowing for type checker

        warnings: list[str] = []

        _check_team_id_ranges(self.march_madness_data, warnings)
        _check_missing_values(self.march_madness_data, warnings)
        _check_compact_vs_detailed(self.march_madness_data, warnings)
        _check_daynum_bounds(self.march_madness_data, warnings)
        _check_regular_season_no_tourney_games(self.march_madness_data, warnings)
        _check_tourney_game_counts(self.march_madness_data, warnings)
        _check_seed_counts(self.march_madness_data, warnings)
        _check_referential_integrity(self.march_madness_data, warnings)

        self._warnings = warnings

        if warnings:
            logger.warning("Validation completed with %d warning(s):", len(warnings))
            for i, w in enumerate(warnings, 1):
                logger.warning("  [%d] %s", i, w)
        else:
            logger.info("All validation checks passed with no warnings.")

        self._validated = True

        return warnings

    def get_regular_season_games(
        self,
        gender: str = "M",
        detailed: bool = False,
        season: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return regular-season game results for the given gender.

        Parameters
        ----------
        gender:
            'M' for men, 'W' for women.
        detailed:
            If True, return detailed box-score results (available from 2003/2010).
        season:
            If provided, filter to a single season.
        """
        self._check_is_validated()

        if gender == "M":
            df = (
                self.march_madness_data.m_reg_detailed
                if detailed
                else self.march_madness_data.m_reg_compact
            )
        elif gender == "W":
            df = (
                self.march_madness_data.w_reg_detailed
                if detailed
                else self.march_madness_data.w_reg_compact
            )
        else:
            raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

        if season is not None:
            df = df[df["Season"] == season].copy().reset_index(drop=True)

        return df

    def get_tourney_games(
        self,
        gender: str = "M",
        detailed: bool = False,
        season: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return NCAA tournament game results for the given gender."""
        self._check_is_validated()

        if gender == "M":
            df = (
                self.march_madness_data.m_tourney_detailed
                if detailed
                else self.march_madness_data.m_tourney_compact
            )
        elif gender == "W":
            df = (
                self.march_madness_data.w_tourney_detailed
                if detailed
                else self.march_madness_data.w_tourney_compact
            )
        else:
            raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

        if season is not None:
            df = df[df["Season"] == season].copy().reset_index(drop=True)

        return df

    def get_seeds_with_numeric(self, gender: str = "M") -> pd.DataFrame:
        """
        Return tournament seeds with an additional integer 'SeedNum' column
        parsed from the alphabetic seed string (e.g., 'W01' → 1).
        """
        self._check_is_validated()

        df = (
            self.march_madness_data.m_tourney_seeds.copy()
            if gender == "M"
            else self.march_madness_data.w_tourney_seeds.copy()
        )
        df["SeedNum"] = df["Seed"].apply(_numeric_seed).astype("int8")
        df["SeedRegion"] = df["Seed"].str[0]
        return df.reset_index(drop=True)

    def get_massey_snapshot(
        self,
        season: int,
        day_num: int,
        system: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return the most recent Massey ordinal ranking for each team as of *day_num*
        within *season*.

        Parameters
        ----------
        season:
            Season year.
        day_num:
            Filter to rankings with RankingDayNum <= day_num (use the most recent
            available ranking per team × system combination).
        system:
            If provided, filter to a single ranking system by name.
        """
        self._check_is_validated()

        df = self.march_madness_data.m_massey_ordinals
        df = df[(df["Season"] == season) & (df["RankingDayNum"] <= day_num)]
        if system is not None:
            df = df[df["SystemName"] == system]

        # Keep only the most recent observation per (TeamID, SystemName)
        df = (
            df.sort_values("RankingDayNum")
            .groupby(["TeamID", "SystemName"], as_index=False)
            .last()
        )
        return df.copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_csv(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load a single CSV, applying the registered dtype schema where available."""
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected data file not found: {path}")

    dtype_spec = _FILE_DTYPES.get(name, {})
    df = pd.read_csv(path, dtype=dtype_spec, low_memory=False)
    logger.debug("Loaded %s: %d rows, %d cols", name, len(df), df.shape[1])
    return df


def _numeric_seed(seed_str: str) -> int:
    """Convert a seed string like 'W01' or 'W11a' to its numeric seed value."""
    return int("".join(filter(str.isdigit, seed_str[:3])))


# ---------------------------------------------------------------------------
# Individual validation checks
# ---------------------------------------------------------------------------


def _check_team_id_ranges(data: MarchMadnessDataClass, warnings: list[str]) -> None:
    """Verify men's IDs are in 1000-1999 and women's are in 3000-3999."""
    men_ids = data.m_teams["TeamID"]
    if not ((men_ids >= 1000) & (men_ids <= 1999)).all():
        raise DataValidationError(
            f"Men's TeamIDs outside 1000-1999: {men_ids[~((men_ids >= 1000) & (men_ids <= 1999))].tolist()}"
        )

    women_ids = data.w_teams["TeamID"]
    if not ((women_ids >= 3000) & (women_ids <= 3999)).all():
        raise DataValidationError(
            f"Women's TeamIDs outside 3000-3999: {women_ids[~((women_ids >= 3000) & (women_ids <= 3999))].tolist()}"
        )

    # Spot-check game files
    for name, df in [
        ("MRegularSeasonCompactResults", data.m_reg_compact),
        ("MNCAATourneyCompactResults", data.m_tourney_compact),
    ]:
        bad_w = df["WTeamID"][(df["WTeamID"] < 1000) | (df["WTeamID"] > 1999)]
        bad_l = df["LTeamID"][(df["LTeamID"] < 1000) | (df["LTeamID"] > 1999)]
        if len(bad_w) or len(bad_l):
            warnings.append(
                f"{name}: unexpected TeamIDs — WTeamID: {bad_w.unique()}, LTeamID: {bad_l.unique()}"
            )

    logger.debug("Team ID range check passed")


def _check_missing_values(data: MarchMadnessDataClass, warnings: list[str]) -> None:
    """Flag any null values in key game-result tables."""
    critical_tables: dict[str, pd.DataFrame] = {
        "m_reg_compact": data.m_reg_compact,
        "w_reg_compact": data.w_reg_compact,
        "m_tourney_compact": data.m_tourney_compact,
        "w_tourney_compact": data.w_tourney_compact,
        "m_tourney_seeds": data.m_tourney_seeds,
        "w_tourney_seeds": data.w_tourney_seeds,
    }
    for table_name, df in critical_tables.items():
        null_counts = df.isnull().sum()
        null_cols = null_counts[null_counts > 0]
        if len(null_cols):
            warnings.append(f"{table_name} has missing values — {null_cols.to_dict()}")

    # Detailed results may have legitimate nulls in box-score cols for older seasons —
    # only warn if the proportion is suspicious
    for table_name, df, min_season in [
        ("m_reg_detailed", data.m_reg_detailed, 2003),
        ("w_reg_detailed", data.w_reg_detailed, 2010),
    ]:
        expected = df[df["Season"] >= min_season]
        box_cols = list(_BOX_SCORE_DTYPES.keys())
        present_cols = [c for c in box_cols if c in expected.columns]
        null_pct = expected[present_cols].isnull().mean()
        high_null = null_pct[null_pct > 0.01]
        if len(high_null):
            warnings.append(
                f"{table_name} (season>={min_season}): >1% nulls in box-score cols — {high_null.to_dict()}"
            )

    logger.debug("Missing-value check complete")


def _check_compact_vs_detailed(
    data: MarchMadnessDataClass, warnings: list[str]
) -> None:
    """
    Every game in a detailed results file should appear in the corresponding
    compact results file (matched on Season, DayNum, WTeamID, LTeamID).
    """
    key_cols = ["Season", "DayNum", "WTeamID", "LTeamID"]

    pairs: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("Men regular season", data.m_reg_compact, data.m_reg_detailed),
        ("Women regular season", data.w_reg_compact, data.w_reg_detailed),
        ("Men tournament", data.m_tourney_compact, data.m_tourney_detailed),
        ("Women tournament", data.w_tourney_compact, data.w_tourney_detailed),
    ]

    for label, compact, detailed in pairs:
        if detailed.empty:
            continue
        compact_keys = compact[key_cols].drop_duplicates()
        detailed_keys = detailed[key_cols].drop_duplicates()
        orphaned = detailed_keys.merge(
            compact_keys, on=key_cols, how="left", indicator=True
        )
        orphaned = orphaned[orphaned["_merge"] == "left_only"]
        if len(orphaned):
            warnings.append(
                f"{label}: {len(orphaned)} detailed rows have no matching compact row"
            )
        else:
            logger.debug(
                "%s: compact↔detailed cross-reference OK (%d detailed games)",
                label,
                len(detailed_keys),
            )


def _check_daynum_bounds(data: MarchMadnessDataClass, warnings: list[str]) -> None:
    """Regular-season files should only contain DayNum 0-132; tournament files 134+."""
    for name, df in [
        ("m_reg_compact", data.m_reg_compact),
        ("w_reg_compact", data.w_reg_compact),
        ("m_reg_detailed", data.m_reg_detailed),
        ("w_reg_detailed", data.w_reg_detailed),
    ]:
        if df.empty:
            continue
        bad = df[df["DayNum"] > 132]
        if len(bad):
            warnings.append(
                f"{name}: {len(bad)} games with DayNum>132 (tournament overlap). Seasons: {bad['Season'].unique()}"
            )

    for name, df in [
        ("m_tourney_compact", data.m_tourney_compact),
        ("w_tourney_compact", data.w_tourney_compact),
    ]:
        if df.empty:
            continue
        bad = df[df["DayNum"] < 134]
        if len(bad):
            warnings.append(
                f"{name}: {len(bad)} games with DayNum<134 (pre-tournament). Seasons: {bad['Season'].unique()}"
            )

    logger.debug("DayNum bounds check complete")


def _check_regular_season_no_tourney_games(
    data: MarchMadnessDataClass, warnings: list[str]
) -> None:
    """
    Confirm no game in the regular-season compact file duplicates a game in
    the tournament compact file.
    """
    key_cols = ["Season", "DayNum", "WTeamID", "LTeamID"]
    for label, reg, tourney in [
        ("Men", data.m_reg_compact, data.m_tourney_compact),
        ("Women", data.w_reg_compact, data.w_tourney_compact),
    ]:
        overlap = reg[key_cols].merge(tourney[key_cols], on=key_cols, how="inner")
        if len(overlap):
            warnings.append(
                f"{label}: {len(overlap)} games appear in both regular season and tournament files"
            )

    logger.debug("Regular-season / tournament overlap check complete")


def _check_tourney_game_counts(
    data: MarchMadnessDataClass, warnings: list[str]
) -> None:
    """
    A standard 64-team bracket produces 63 games. Seasons with First Four
    produce 67 games. Flag any season outside the range [60, 68].
    """
    for label, df in [
        ("Men", data.m_tourney_compact),
        ("Women", data.w_tourney_compact),
    ]:
        if df.empty:
            continue
        counts = df.groupby("Season").size()
        anomalous = counts[(counts < 60) | (counts > 68)]
        if len(anomalous):
            warnings.append(
                f"{label} tournament: unusual game counts per season — {anomalous.to_dict()}"
            )

    logger.debug("Tournament game-count check complete")


def _check_seed_counts(data: MarchMadnessDataClass, warnings: list[str]) -> None:
    """
    Each tournament season should have 64 or 68 seeds (First Four adds 4 play-in teams).
    """
    for label, df in [("Men", data.m_tourney_seeds), ("Women", data.w_tourney_seeds)]:
        if df.empty:
            continue
        counts = df.groupby("Season").size()
        anomalous = counts[~counts.isin([64, 65, 68])]
        if len(anomalous):
            warnings.append(
                f"{label} seeds: unexpected seed count per season — {anomalous.to_dict()}"
            )

    logger.debug("Seed count check complete")


def _check_referential_integrity(
    data: MarchMadnessDataClass, warnings: list[str]
) -> None:
    """
    Verify that TeamIDs referenced in game files exist in the master teams table.
    """
    m_valid_ids = set(data.m_teams["TeamID"])
    w_valid_ids = set(data.w_teams["TeamID"])

    checks: list[tuple[str, pd.DataFrame, set[int]]] = [
        ("m_reg_compact WTeamID", data.m_reg_compact, m_valid_ids),
        ("m_reg_compact LTeamID", data.m_reg_compact, m_valid_ids),
        ("m_tourney_compact WTeamID", data.m_tourney_compact, m_valid_ids),
        ("w_reg_compact WTeamID", data.w_reg_compact, w_valid_ids),
        ("w_tourney_compact WTeamID", data.w_tourney_compact, w_valid_ids),
    ]

    for label, df, valid_ids in checks:
        col = "WTeamID" if "WTeamID" in label else "LTeamID"
        unknown = set(df[col].unique()) - valid_ids
        if unknown:
            warnings.append(
                f"{label}: {len(unknown)} unknown team IDs — {sorted(unknown)[:10]}"
            )

    logger.debug("Referential integrity check complete")


# ---------------------------------------------------------------------------
# Entry point — runs basic validation when executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    data_holder = MarchMadnessData(data_dir=DATA_DIR)
    data_holder.load_all_data()
    data_holder.validate_data()

    # Print a brief summary
    print("\n=== Data Summary ===")
    print(
        f"Men's regular season games (compact):   {len(data_holder.march_madness_data.m_reg_compact):>9,}"
    )
    print(
        f"Men's regular season games (detailed):  {len(data_holder.march_madness_data.m_reg_detailed):>9,}"
    )
    print(
        f"Men's tournament games (compact):       {len(data_holder.march_madness_data.m_tourney_compact):>9,}"
    )
    print(
        f"Women's regular season games (compact): {len(data_holder.march_madness_data.w_reg_compact):>9,}"
    )
    print(
        f"Women's regular season games (detailed):{len(data_holder.march_madness_data.w_reg_detailed):>9,}"
    )
    print(
        f"Women's tournament games (compact):     {len(data_holder.march_madness_data.w_tourney_compact):>9,}"
    )
    print(
        f"Men's Massey ordinal rows:              {len(data_holder.march_madness_data.m_massey_ordinals):>9,}"
    )
    print(
        f"Men's teams:                            {len(data_holder.march_madness_data.m_teams):>9,}"
    )
    print(
        f"Women's teams:                          {len(data_holder.march_madness_data.w_teams):>9,}"
    )
    print(
        f"Seasons (men):                          {data_holder.march_madness_data.m_seasons['Season'].min()}-{data_holder.march_madness_data.m_seasons['Season'].max()}"
    )
    print(
        f"Seasons (women):                        {data_holder.march_madness_data.w_seasons['Season'].min()}-{data_holder.march_madness_data.w_seasons['Season'].max()}"
    )
