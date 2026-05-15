"""Add round_of_tournament columns to predictions.csv using bracket structure."""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

ROUND_NAMES: dict[int, str] = {
    0: "First Four",
    1: "Round of 64",
    2: "Round of 32",
    3: "Sweet 16",
    4: "Elite 8",
    5: "Final Four",
    6: "Championship",
}


def _parse_slot_round(slot: str) -> int:
    """Extract round number from a slot name.

    Play-in slots (e.g. 'X16', 'Y11') have no 'R' prefix → round 0.
    Regular slots (e.g. 'R1W1', 'R6CH') → integer after 'R'.
    """
    match = re.match(r"R(\d)", slot)
    if match:
        return int(match.group(1))
    return 0  # play-in slot


def _build_bracket_tree(
    slots_df: pd.DataFrame,
) -> dict[str, tuple[int, str, str]]:
    """Build slot → (round, child1, child2) mapping from tournament slots."""
    tree: dict[str, tuple[int, str, str]] = {}
    for _, row in slots_df.iterrows():
        slot = row["Slot"]
        round_num = _parse_slot_round(slot)
        tree[slot] = (round_num, row["StrongSeed"], row["WeakSeed"])
    return tree


def _expand_slot_to_seeds(
    slot: str,
    tree: dict[str, tuple[int, str, str]],
    cache: dict[str, frozenset[str]],
) -> frozenset[str]:
    """Recursively expand a slot to the set of all seed strings that feed into it."""
    if slot in cache:
        return cache[slot]

    if slot not in tree:
        # It's a leaf seed string (e.g. 'W01', 'X16a')
        result = frozenset({slot})
        cache[slot] = result
        return result

    _, child1, child2 = tree[slot]
    seeds = _expand_slot_to_seeds(child1, tree, cache) | _expand_slot_to_seeds(
        child2, tree, cache
    )
    cache[slot] = seeds
    return seeds


def _build_seed_pair_round_map(
    tree: dict[str, tuple[int, str, str]],
) -> dict[tuple[str, str], int]:
    """For every pair of seeds, find the earliest round they can meet."""
    cache: dict[str, frozenset[str]] = {}
    # Expand all slots
    for slot in tree:
        _expand_slot_to_seeds(slot, tree, cache)

    # Collect (slot_round, seed_set) sorted by round ascending
    slot_seeds: list[tuple[int, frozenset[str]]] = []
    for slot, (round_num, _, _) in tree.items():
        slot_seeds.append((round_num, cache[slot]))
    slot_seeds.sort(key=lambda x: x[0])

    # For each pair, find the lowest round slot containing both
    # First, collect all unique seeds
    all_seeds: set[str] = set()
    for _, seeds in slot_seeds:
        all_seeds |= seeds

    pair_round: dict[tuple[str, str], int] = {}
    for round_num, seeds in slot_seeds:
        for s1, s2 in combinations(seeds, 2):
            key = (min(s1, s2), max(s1, s2))
            if key not in pair_round:
                pair_round[key] = round_num

    return pair_round


def _build_team_to_seed(seeds_df: pd.DataFrame) -> dict[int, str]:
    """Build TeamID → Seed string mapping from seeds data."""
    return dict(zip(seeds_df["TeamID"].astype(int), seeds_df["Seed"]))


def add_tournament_rounds(
    predictions_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Add round_num and round_name columns to predictions CSV."""
    preds = pd.read_csv(predictions_path)

    # Load 2026 seeds and slots for both genders
    m_seeds = pd.read_csv(DATA_DIR / "MNCAATourneySeeds.csv")
    w_seeds = pd.read_csv(DATA_DIR / "WNCAATourneySeeds.csv")
    m_slots = pd.read_csv(DATA_DIR / "MNCAATourneySlots.csv")
    w_slots = pd.read_csv(DATA_DIR / "WNCAATourneySlots.csv")

    m_seeds_2026 = m_seeds[m_seeds["Season"] == 2026]
    w_seeds_2026 = w_seeds[w_seeds["Season"] == 2026]
    m_slots_2026 = m_slots[m_slots["Season"] == 2026]
    w_slots_2026 = w_slots[w_slots["Season"] == 2026]

    # Build TeamID → Seed mappings
    m_team_to_seed = _build_team_to_seed(m_seeds_2026)
    w_team_to_seed = _build_team_to_seed(w_seeds_2026)
    team_to_seed = {**m_team_to_seed, **w_team_to_seed}

    # Build bracket trees and seed-pair-to-round maps
    m_tree = _build_bracket_tree(m_slots_2026)
    w_tree = _build_bracket_tree(w_slots_2026)
    m_pair_round = _build_seed_pair_round_map(m_tree)
    w_pair_round = _build_seed_pair_round_map(w_tree)

    # For each game, determine the round
    round_nums: list[int] = []
    for _, row in preds.iterrows():
        parts = row["game_id"].split("_")
        team_a = int(parts[1])
        team_b = int(parts[2])

        seed_a = team_to_seed.get(team_a)
        seed_b = team_to_seed.get(team_b)

        if seed_a is None or seed_b is None:
            round_nums.append(-1)
            continue

        key = (min(seed_a, seed_b), max(seed_a, seed_b))

        # Determine gender from TeamID range
        if team_a < 2000:
            round_num = m_pair_round.get(key, -1)
        else:
            round_num = w_pair_round.get(key, -1)

        round_nums.append(round_num)

    # Insert columns between pred_ts and actual
    pred_ts_idx = preds.columns.get_loc("pred_ts")
    preds.insert(pred_ts_idx + 1, "round_num", round_nums)
    preds.insert(pred_ts_idx + 2, "round_name", [ROUND_NAMES.get(r, "Unknown") for r in round_nums])

    preds.to_csv(output_path, index=False)
    return preds


if __name__ == "__main__":
    predictions_path = PROJECT_ROOT / "predictions.csv"
    output_path = PROJECT_ROOT / "predictions_with_rounds.csv"

    result = add_tournament_rounds(predictions_path, output_path)

    # Verification
    print(f"Output shape: {result.shape}")
    print(f"\nColumn order: {list(result.columns)}")
    print(f"\nRound distribution:")
    print(result["round_name"].value_counts().sort_index())
    print(f"\nAny unknown rounds: {(result['round_num'] == -1).sum()}")
    print(f"\nSample rows:")
    print(result[["game_id", "a_seed_num", "b_seed_num", "round_num", "round_name"]].head(10))

    # Spot checks
    print("\n--- Spot Checks ---")
    # 1v16 same region should be Round of 64
    check_1v16 = result[(result["a_seed_num"] == 1) & (result["b_seed_num"] == 16)]
    print(f"1v16 matchups rounds: {check_1v16['round_name'].unique()}")

    # Play-in games (First Four)
    first_four = result[result["round_num"] == 0]
    print(f"First Four games: {len(first_four)}")
    if len(first_four) > 0:
        print(first_four[["game_id", "TeamA_name", "TeamB_name", "round_name"]].to_string())
