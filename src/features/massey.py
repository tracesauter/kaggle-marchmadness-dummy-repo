"""
massey.py — Massey ordinal aggregate features for March Madness 2026.

Computes per-team aggregate statistics across all available ranking systems
at a given point in the season. These aggregates distil ~196 ranking systems
into a compact set of features for the Stage 2 tournament prediction model.

Massey ordinals are available for men only (MMasseyOrdinals.csv), covering
seasons 2003–2026. For women's data, all features are NaN.

Provides:
  - compute_massey_aggregates: per-team aggregate features for one season.

Usage:
    from src.features.massey import compute_massey_aggregates

    df = compute_massey_aggregates(season=2024, gender="M", data=loader)
    # DataFrame: TeamID, massey_median_rank, massey_mean_rank, ...
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from src.data_loading import MarchMadnessData

logger = logging.getLogger(__name__)

# Day number to use for pre-tournament snapshot (latest before NCAA tournament).
_DEFAULT_DAY_NUM: int = 133

# Columns produced by this module.
_AGGREGATE_COLUMNS: list[str] = [
    "massey_median_rank",
    "massey_mean_rank",
    "massey_std_rank",
    "massey_n_systems",
]


def compute_massey_aggregates(
    season: int,
    gender: str,
    data: MarchMadnessData,
    day_num: int = _DEFAULT_DAY_NUM,
) -> pd.DataFrame:
    """Compute per-team Massey ordinal aggregate features.

    For each team with at least one ranking system available, computes:
      - massey_median_rank: median rank across all systems
      - massey_mean_rank: mean rank across all systems
      - massey_std_rank: standard deviation of ranks across systems
      - massey_n_systems: number of systems that ranked this team

    Parameters
    ----------
    season:
        Season year (e.g., 2024).
    gender:
        'M' for men, 'W' for women. Women's data always returns an empty
        DataFrame since no women's Massey ordinals exist.
    data:
        Loaded and validated MarchMadnessData instance.
    day_num:
        Inclusive upper bound on RankingDayNum. Defaults to 133 (the latest
        pre-tournament snapshot).

    Returns
    -------
    pd.DataFrame
        Columns: TeamID, massey_median_rank, massey_mean_rank,
        massey_std_rank, massey_n_systems. Empty for women or seasons
        without Massey data.
    """
    empty = pd.DataFrame(columns=["TeamID"] + _AGGREGATE_COLUMNS)

    if gender == "W":
        logger.debug(
            "Massey ordinals not available for women; returning empty DataFrame."
        )
        return empty

    if gender != "M":
        raise ValueError(f"gender must be 'M' or 'W', got {gender!r}")

    snapshot = data.get_massey_snapshot(season=season, day_num=day_num)

    if snapshot.empty:
        logger.info(
            "No Massey ordinal data for season=%d, day_num=%d.", season, day_num
        )
        return empty

    # Aggregate across ranking systems per team.
    agg = snapshot.groupby("TeamID")["OrdinalRank"].agg(
        massey_median_rank="median",
        massey_mean_rank="mean",
        massey_std_rank="std",
        massey_n_systems="count",
    )

    # Single-system teams get std=NaN from pandas; fill with 0.
    agg["massey_std_rank"] = agg["massey_std_rank"].fillna(0.0)

    result = agg.reset_index()

    logger.info(
        "Massey aggregates: season=%d, teams=%d, median systems/team=%.0f.",
        season,
        len(result),
        result["massey_n_systems"].median(),
    )

    return result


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

    counts = [0, 0]  # [passed, failed]

    def _check(label: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{status}] {label}{suffix}")
        counts[0 if condition else 1] += 1

    print("\n" + "=" * 60)
    print("  Massey Ordinal Aggregates — Sanity Checks")
    print("=" * 60)

    # 1. Men 2024 should have data
    df_m2024 = compute_massey_aggregates(2024, "M", loader)
    _check(
        "M/2024 returns non-empty",
        len(df_m2024) > 0,
        f"{len(df_m2024)} teams",
    )

    # 2. Expected columns
    expected_cols = {"TeamID"} | set(_AGGREGATE_COLUMNS)
    _check(
        "Expected columns present",
        set(df_m2024.columns) == expected_cols,
    )

    # 3. No NaN in median/mean ranks
    _check(
        "No NaN in median rank",
        not df_m2024["massey_median_rank"].isna().any(),
    )
    _check(
        "No NaN in mean rank",
        not df_m2024["massey_mean_rank"].isna().any(),
    )

    # 4. Ranks are positive integers or floats > 0
    _check(
        "All ranks positive",
        bool((df_m2024["massey_median_rank"] > 0).all()),
    )

    # 5. n_systems is positive
    _check(
        "All n_systems > 0",
        bool((df_m2024["massey_n_systems"] > 0).all()),
    )

    # 6. Women returns empty
    df_w2024 = compute_massey_aggregates(2024, "W", loader)
    _check("W/2024 returns empty", len(df_w2024) == 0)

    # 7. Pre-Massey season (M/2002) returns empty
    df_m2002 = compute_massey_aggregates(2002, "M", loader)
    _check("M/2002 (pre-Massey) returns empty", len(df_m2002) == 0)

    # 8. Reasonable rank values for 2024
    _check(
        "Median rank range reasonable",
        bool(df_m2024["massey_median_rank"].min() >= 1),
        f"min={df_m2024['massey_median_rank'].min():.1f}, "
        f"max={df_m2024['massey_median_rank'].max():.1f}",
    )

    print(f"\n{'=' * 60}")
    print(f"  Results: {counts[0]} passed, {counts[1]} failed")
    print(f"{'=' * 60}")

    print("\n  Sample output (M/2024, first 5 rows):")
    print(df_m2024.head().to_string(index=False))
    print(f"\n  Stats:\n{df_m2024.describe().to_string()}")

    sys.exit(0 if counts[1] == 0 else 1)
