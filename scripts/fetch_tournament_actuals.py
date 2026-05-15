"""Fetch 2026 NCAA tournament results from ESPN and update predictions CSV.

Fetches actual game scores from ESPN's public scoreboard API, maps team names
to Kaggle TeamIDs via the spellings files, and verifies/fills the 'actual'
column in predictions_with_rounds.csv.

Usage:
    PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
    /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
    scripts/fetch_tournament_actuals.py [--dry-run]

Re-runnable: running again after new games are played will pick up new results
and re-verify existing entries.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ESPN API endpoints (groups=100 filters to NCAA tournament)
_ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball"
_ESPN_ENDPOINTS: dict[str, str] = {
    "M": f"{_ESPN_BASE}/mens-college-basketball/scoreboard",
    "W": f"{_ESPN_BASE}/womens-college-basketball/scoreboard",
}

# Tournament DayNum range (134 = First Four, ~155 = Championship)
_TOURNEY_START_DAYNUM = 134
_TOURNEY_END_DAYNUM = 155

# Retry settings
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 1.0  # seconds
_REQUEST_DELAY = 0.5  # courtesy sleep between requests
_REQUEST_TIMEOUT = 10  # seconds


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GameResult:
    """A completed tournament game fetched from ESPN."""

    team_a_name: str
    team_a_score: int
    team_b_name: str
    team_b_score: int
    gender: str  # "M" or "W"
    date_str: str  # "YYYYMMDD"


# ---------------------------------------------------------------------------
# TeamMatcher
# ---------------------------------------------------------------------------


class TeamMatcher:
    """Maps ESPN team names to Kaggle TeamIDs using spellings files."""

    # Known ESPN → spellings-file aliases for names that don't match directly.
    # Add entries here if the script logs unresolved teams.
    _ALIASES: dict[str, str] = {
        "uc irvine": "uc-irvine",
        "ucf": "central florida",
        "usc": "southern california",
        "lsu": "louisiana st",
        "smu": "southern methodist",
        "vcu": "virginia commonwealth",
        "byu": "brigham young",
        "tcu": "texas christian",
        "utep": "tx el paso",
        "unlv": "nevada-las vegas",
        "umbc": "maryland-baltimore county",
        "ut arlington": "tx-arlington",
        "ut martin": "tennessee-martin",
        "ut rio grande valley": "tx rio grande",
        "utsa": "ut san antonio",
        "lipscomb": "lipscomb",
        "little rock": "ar little rock",
        "omaha": "nebraska omaha",
        "seattle u": "seattle",
        "loyola chicago": "loyola-chicago",
        "miami": "miami fl",
        "queens university": "queens nc",
    }

    def __init__(self, data_dir: Path) -> None:
        self._spellings: dict[str, dict[str, int]] = {
            "M": self._load_spellings(data_dir / "MTeamSpellings.csv"),
            "W": self._load_spellings(data_dir / "WTeamSpellings.csv"),
        }
        logger.info(
            "TeamMatcher loaded: M=%d spellings, W=%d spellings",
            len(self._spellings["M"]),
            len(self._spellings["W"]),
        )

    @staticmethod
    def _load_spellings(path: Path) -> dict[str, int]:
        """Load spellings CSV into {lowercase_name: team_id} dict."""
        spellings: dict[str, int] = {}
        with open(path, encoding="latin-1") as f:
            header = True
            for line in f:
                if header:
                    header = False
                    continue
                # CSV format: TeamNameSpelling,TeamID
                # Some names contain commas, so split from the right
                parts = line.strip().rsplit(",", 1)
                if len(parts) == 2:
                    name, team_id_str = parts
                    spellings[name.lower().strip()] = int(team_id_str.strip())
        return spellings

    def resolve(self, espn_name: str, gender: str) -> int | None:
        """Resolve an ESPN team name to a Kaggle TeamID.

        Cascading lookup: exact → normalized → alias → fuzzy → None.
        """
        lookup = self._spellings[gender]
        name = espn_name.lower().strip()

        # Step 1: Exact match
        if name in lookup:
            return lookup[name]

        # Step 2: Normalize (strip periods, collapse whitespace, hyphens→spaces)
        normalized = name.replace(".", "").replace("-", " ")
        normalized = " ".join(normalized.split())
        if normalized in lookup:
            return lookup[normalized]

        # Step 3: Hardcoded aliases
        alias = self._ALIASES.get(normalized) or self._ALIASES.get(name)
        if alias and alias.lower() in lookup:
            return lookup[alias.lower()]

        # Step 4: Fuzzy match
        candidates = difflib.get_close_matches(name, lookup.keys(), n=1, cutoff=0.8)
        if candidates:
            matched = candidates[0]
            logger.warning(
                "Fuzzy match: ESPN '%s' → spellings '%s' (ID %d) [%s]. "
                "Consider adding to _ALIASES.",
                espn_name,
                matched,
                lookup[matched],
                gender,
            )
            return lookup[matched]

        # Step 5: Try with just the first word (handles "Saint Mary's" → "saint mary's")
        # and also try displayName-style variations
        for variant in [
            name.replace("'", "`"),  # backtick variant
            name.replace("'", "'"),  # curly quote
        ]:
            if variant in lookup:
                return lookup[variant]

        logger.error(
            "UNRESOLVED: ESPN '%s' [%s] — no match found. Add to _ALIASES.",
            espn_name,
            gender,
        )
        return None


# ---------------------------------------------------------------------------
# ESPNFetcher
# ---------------------------------------------------------------------------


class ESPNFetcher:
    """Fetches tournament game results from ESPN's scoreboard API."""

    def __init__(self, data_dir: Path) -> None:
        self._day_zero = self._load_day_zero(data_dir / "MSeasons.csv")

    @staticmethod
    def _load_day_zero(path: Path) -> datetime:
        """Load DayZero for the 2026 season from MSeasons.csv."""
        df = pd.read_csv(path)
        row = df[df["Season"] == 2026].iloc[0]
        return datetime.strptime(row["DayZero"], "%m/%d/%Y")

    def _daynum_to_date(self, daynum: int) -> datetime:
        """Convert a DayNum to a calendar date."""
        return self._day_zero + timedelta(days=daynum)

    def _fetch_url(self, url: str) -> dict | None:
        """Fetch JSON from URL with retries and backoff."""
        for attempt in range(_MAX_RETRIES):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "MarchMadness2026/1.0"},
                )
                with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
                wait = _RETRY_BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    "Fetch attempt %d/%d failed for %s: %s. Retrying in %.1fs.",
                    attempt + 1,
                    _MAX_RETRIES,
                    url,
                    e,
                    wait,
                )
                time.sleep(wait)
        logger.error("All retries exhausted for %s", url)
        return None

    def fetch_all_results(self) -> list[GameResult]:
        """Fetch all completed tournament games from ESPN."""
        start_date = self._daynum_to_date(_TOURNEY_START_DAYNUM)
        end_date = min(
            self._daynum_to_date(_TOURNEY_END_DAYNUM),
            datetime.now(),
        )

        logger.info(
            "Fetching ESPN results from %s to %s",
            start_date.strftime("%Y-%m-%d"),
            end_date.strftime("%Y-%m-%d"),
        )

        results: list[GameResult] = []
        current = start_date
        while current <= end_date:
            date_str = current.strftime("%Y%m%d")
            for gender, endpoint in _ESPN_ENDPOINTS.items():
                url = f"{endpoint}?dates={date_str}&groups=100"
                data = self._fetch_url(url)
                if data is None:
                    current += timedelta(days=1)
                    continue

                events = data.get("events", [])
                for event in events:
                    game = self._parse_event(event, gender, date_str)
                    if game is not None:
                        results.append(game)

                time.sleep(_REQUEST_DELAY)

            current += timedelta(days=1)

        logger.info("Fetched %d completed tournament games from ESPN", len(results))
        return results

    @staticmethod
    def _parse_event(
        event: dict, gender: str, date_str: str
    ) -> GameResult | None:
        """Parse a single ESPN event into a GameResult, or None if incomplete."""
        status = event.get("status", {}).get("type", {})
        if not status.get("completed", False):
            return None

        competitions = event.get("competitions", [])
        if not competitions:
            return None

        competitors = competitions[0].get("competitors", [])
        if len(competitors) != 2:
            return None

        teams: list[tuple[str, int]] = []
        for comp in competitors:
            team_info = comp.get("team", {})
            name = team_info.get("location", "")
            score_str = comp.get("score", "")
            if not name or not score_str:
                return None
            try:
                score = int(score_str)
            except ValueError:
                return None
            teams.append((name, score))

        return GameResult(
            team_a_name=teams[0][0],
            team_a_score=teams[0][1],
            team_b_name=teams[1][0],
            team_b_score=teams[1][1],
            gender=gender,
            date_str=date_str,
        )


# ---------------------------------------------------------------------------
# ActualsUpdater
# ---------------------------------------------------------------------------


class ActualsUpdater:
    """Orchestrates fetching, matching, verifying, and updating actuals."""

    def __init__(
        self,
        predictions_path: Path,
        data_dir: Path,
    ) -> None:
        self._predictions_path = predictions_path
        self._matcher = TeamMatcher(data_dir)
        self._fetcher = ESPNFetcher(data_dir)
        self._df = pd.read_csv(predictions_path)
        logger.info(
            "Loaded predictions: %d rows, %d with existing actuals",
            len(self._df),
            self._df["actual"].notna().sum(),
        )

    def run(self, dry_run: bool = False, output_path: Path | None = None) -> None:
        """Fetch results, verify/fill actuals, optionally write output."""
        results = self._fetcher.fetch_all_results()

        verified = 0
        discrepancies: list[str] = []
        new_fills = 0
        unresolved = 0
        unmatched = 0

        for game in results:
            # Resolve team names to IDs
            id_a = self._matcher.resolve(game.team_a_name, game.gender)
            id_b = self._matcher.resolve(game.team_b_name, game.gender)

            if id_a is None or id_b is None:
                unresolved += 1
                continue

            # Orient canonically: lower ID = TeamA
            if id_a < id_b:
                actual_diff = game.team_a_score - game.team_b_score
                canonical_a, canonical_b = id_a, id_b
            else:
                actual_diff = game.team_b_score - game.team_a_score
                canonical_a, canonical_b = id_b, id_a

            game_id = f"2026_{canonical_a}_{canonical_b}"
            actual_diff_float = float(actual_diff)

            # Find matching row in predictions
            mask = self._df["game_id"] == game_id
            if not mask.any():
                logger.warning(
                    "UNMATCHED game_id %s (%s vs %s) — not in predictions CSV",
                    game_id,
                    game.team_a_name,
                    game.team_b_name,
                )
                unmatched += 1
                continue

            idx = self._df.index[mask][0]
            existing = self._df.at[idx, "actual"]

            if pd.isna(existing):
                # NEW: fill in missing actual
                self._df.at[idx, "actual"] = actual_diff_float
                new_fills += 1
                logger.info(
                    "NEW       %s  %-20s vs %-20s  actual=%.1f",
                    game_id,
                    game.team_a_name,
                    game.team_b_name,
                    actual_diff_float,
                )
            elif abs(existing - actual_diff_float) < 0.5:
                # VERIFIED: existing matches
                verified += 1
            else:
                # DISCREPANCY: existing differs from ESPN
                msg = (
                    f"DISCREP   {game_id}  "
                    f"{game.team_a_name} vs {game.team_b_name}  "
                    f"existing={existing:.1f}  ESPN={actual_diff_float:.1f}"
                )
                discrepancies.append(msg)
                logger.warning(msg)
                # Auto-correct to ESPN value
                self._df.at[idx, "actual"] = actual_diff_float

        # --- Summary report ---
        total_actuals = self._df["actual"].notna().sum()
        logger.info("=" * 70)
        logger.info("SUMMARY")
        logger.info("=" * 70)
        logger.info("ESPN games fetched:    %d", len(results))
        logger.info("Verified (correct):    %d", verified)
        logger.info("Discrepancies (fixed): %d", len(discrepancies))
        logger.info("New fills:             %d", new_fills)
        logger.info("Unresolved teams:      %d", unresolved)
        logger.info("Unmatched game_ids:    %d", unmatched)
        logger.info("Total actuals now:     %d / %d rows", total_actuals, len(self._df))

        if discrepancies:
            logger.info("-" * 70)
            logger.info("DISCREPANCIES (corrected to ESPN values):")
            for d in discrepancies:
                logger.info("  %s", d)

        # --- Write output ---
        if dry_run:
            logger.info("DRY RUN — no file written.")
        else:
            out = output_path or self._predictions_path
            self._df.to_csv(out, index=False)
            logger.info("Updated CSV written to %s", out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch 2026 NCAA tournament results and update predictions CSV.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PROJECT_ROOT / "predictions_with_rounds.csv",
        help="Path to predictions CSV (default: predictions_with_rounds.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: overwrite --predictions file).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Path to data directory (default: data/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report only, do not write updated CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    updater = ActualsUpdater(
        predictions_path=args.predictions,
        data_dir=args.data_dir,
    )
    updater.run(dry_run=args.dry_run, output_path=args.output)


if __name__ == "__main__":
    main()
