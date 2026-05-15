"""
pom_ordinal.py — POM (Pomeroy) ordinal rank extraction for March Madness 2026.

Extracts the KenPom/Pomeroy ranking specifically from Massey ordinals, using
the most recent observation before the tournament (RankingDayNum <= day_num).

Massey ordinals are available for men only (MMasseyOrdinals.csv), covering
seasons 2003-2026. For women's data, returns an empty DataFrame.

Provides:
  - compute_pom_ordinal: per-team POM rank for one season.

Usage:
    from src.features.pom_ordinal import compute_pom_ordinal

    df = compute_pom_ordinal(season=2024, gender="M", data=loader)
    # DataFrame: TeamID, pom_rank
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)

_DEFAULT_DAY_NUM: int = 133
_SYSTEM_NAME: str = "POM"


def compute_pom_ordinal(
    season: int,
    gender: str,
    data: MarchMadnessData,
    day_num: int = _DEFAULT_DAY_NUM,
) -> pd.DataFrame:
    """Extract POM (Pomeroy) ordinal rank per team.

    Parameters
    ----------
    season:
        Season year (e.g., 2024).
    gender:
        'M' for men, 'W' for women. Women always returns empty.
    data:
        Loaded and validated MarchMadnessData instance.
    day_num:
        Inclusive upper bound on RankingDayNum. Defaults to 133.

    Returns
    -------
    pd.DataFrame
        Columns: TeamID, pom_rank. Empty for women or seasons without POM data.
    """
    empty = pd.DataFrame(columns=["TeamID", "pom_rank"])

    if gender == "W":
        logger.debug("POM ordinals not available for women; returning empty DataFrame.")
        return empty

    if gender != "M":
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    snapshot = data.get_massey_snapshot(
        season=season, day_num=day_num, system=_SYSTEM_NAME
    )

    if snapshot.empty:
        logger.info("No POM data for season=%d, day_num=%d.", season, day_num)
        return empty

    result = snapshot[["TeamID", "OrdinalRank"]].rename(
        columns={"OrdinalRank": "pom_rank"}
    )

    logger.info("POM ordinal: season=%d, teams=%d.", season, len(result))

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entry point — sanity checks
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
    print("  POM Ordinal — Sanity Checks")
    print("=" * 60)

    # 1. Men 2024 should have data
    df_m2024 = compute_pom_ordinal(2024, "M", loader)
    _check("M/2024 returns non-empty", len(df_m2024) > 0, f"{len(df_m2024)} teams")

    # 2. Expected columns
    _check(
        "Expected columns present",
        set(df_m2024.columns) == {"TeamID", "pom_rank"},
    )

    # 3. No NaN
    _check("No NaN in pom_rank", not df_m2024["pom_rank"].isna().any())

    # 4. Ranks are positive
    _check("All ranks positive", bool((df_m2024["pom_rank"] > 0).all()))

    # 5. Reasonable range (should be 1 to ~360)
    _check(
        "Rank range reasonable",
        bool(df_m2024["pom_rank"].min() >= 1),
        f"min={df_m2024['pom_rank'].min()}, max={df_m2024['pom_rank'].max()}",
    )

    # 6. Women returns empty
    df_w2024 = compute_pom_ordinal(2024, "W", loader)
    _check("W/2024 returns empty", len(df_w2024) == 0)

    # 7. Pre-Massey season returns empty
    df_m2002 = compute_pom_ordinal(2002, "M", loader)
    _check("M/2002 (pre-Massey) returns empty", len(df_m2002) == 0)

    print(f"\n{'=' * 60}")
    print(f"  Results: {counts[0]} passed, {counts[1]} failed")
    print(f"{'=' * 60}")

    print("\n  Sample output (M/2024, first 10 rows):")
    print(df_m2024.head(10).to_string(index=False))

    sys.exit(0 if counts[1] == 0 else 1)
