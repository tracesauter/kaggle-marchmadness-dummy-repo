"""Dataset and preprocessing for the transformer-based Stage 2 model.

Provides feature group definitions, z-score standardization, and a PyTorch
Dataset with A/B swap augmentation for training antisymmetric tournament
prediction models.

Feature groups follow the specification in ``feature_groups.txt``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature group column definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureConfig:
    """Single source of truth for column-to-group mapping.

    All column lists correspond exactly to the feature group specification
    in ``feature_groups.txt`` Sections 3-4.
    """

    # Group 3: Matchup Strength Differentials (15 raw + 1 derived = 16)
    GROUP_3_COLS: tuple[str, ...] = (
        "cf_logit_diff",
        "ncf_logit_diff",
        "elo_diff_k15",
        "elo_diff_k35",
        "elo_win_prob_k15",
        "elo_win_prob_k25",
        "elo_win_prob_k35",
        "seed_diff",
        "diff_ss_win_rate",
        "diff_ss_pts_per_game",
        "diff_ss_margin_avg",
        "diff_ss_pythagorean_wp",
        "diff_ss_sos_win_rate",
        "diff_conf_reg_season_margin_avg",
        "diff_conf_conf_standing_rank",
        # scoring_overlap is derived and appended at position 15
    )

    # Group 4: Team A Quality Profile (11 raw + 1 derived = 12)
    GROUP_4_COLS: tuple[str, ...] = (
        "cf_prob_a_wins",
        "ncf_prob_a_wins",
        "A_elo_k15",
        "A_elo_k25",
        "A_elo_k35",
        "A_seed",
        "A_ss_win_rate",
        "A_ss_margin_avg",
        "A_ss_pythagorean_wp",
        "A_ss_sos_win_rate",
        "A_conf_conf_standing_rank",
        # A_consistency is derived and appended at position 11
    )

    # Group 5: Team B Quality Profile (mirror of Group 4)
    GROUP_5_COLS: tuple[str, ...] = (
        "cf_prob_b_wins",
        "ncf_prob_b_wins",
        "B_elo_k15",
        "B_elo_k25",
        "B_elo_k35",
        "B_seed",
        "B_ss_win_rate",
        "B_ss_margin_avg",
        "B_ss_pythagorean_wp",
        "B_ss_sos_win_rate",
        "B_conf_conf_standing_rank",
        # B_consistency is derived and appended at position 11
    )

    # Group 6: Conference Tournament & Clutch (14 raw features)
    GROUP_6_RAW_COLS: tuple[str, ...] = (
        "A_conf_close_game_win_rate",
        "B_conf_close_game_win_rate",
        "A_conf_close_game_count",
        "B_conf_close_game_count",
        "diff_conf_close_game_win_rate",
        "A_conf_conf_tourney_games_played",
        "B_conf_conf_tourney_games_played",
        "A_conf_conf_tourney_win_rate",
        "B_conf_conf_tourney_win_rate",
        "A_conf_conf_tourney_margin_avg",
        "B_conf_conf_tourney_margin_avg",
        "diff_conf_conf_tourney_margin_avg",
        "A_conf_won_conf_tourney",
        "B_conf_won_conf_tourney",
    )

    # Group 6 NaN indicator specs: (indicator_name, source_columns)
    # Each indicator is 1 if ANY of its source columns were NaN in the raw data.
    GROUP_6_NAN_INDICATORS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("nan_ind_A_close_game_win_rate", ("A_conf_close_game_win_rate",)),
        ("nan_ind_B_close_game_win_rate", ("B_conf_close_game_win_rate",)),
        ("nan_ind_A_conf_tourney", (
            "A_conf_conf_tourney_games_played",
            "A_conf_conf_tourney_win_rate",
            "A_conf_conf_tourney_margin_avg",
            "A_conf_won_conf_tourney",
        )),
        ("nan_ind_B_conf_tourney", (
            "B_conf_conf_tourney_games_played",
            "B_conf_conf_tourney_win_rate",
            "B_conf_conf_tourney_margin_avg",
            "B_conf_won_conf_tourney",
        )),
        ("nan_ind_diff_close_game_win_rate", ("diff_conf_close_game_win_rate",)),
        ("nan_ind_diff_conf_tourney_margin", ("diff_conf_conf_tourney_margin_avg",)),
        ("nan_ind_won_conf_tourney", (
            "A_conf_won_conf_tourney",
            "B_conf_won_conf_tourney",
        )),
    )

    # Group 7: Advanced Box Score Analytics (17 raw features)
    GROUP_7_RAW_COLS: tuple[str, ...] = (
        "tree_pred_point_diff",
        "tree_pred_point_diff_abs",
        "tree_pred_point_total",
        "A_tree_team_net_rating",
        "B_tree_team_net_rating",
        "A_tree_team_off_rating",
        "B_tree_team_off_rating",
        "A_tree_team_def_rating",
        "B_tree_team_def_rating",
        "A_tree_team_efg_pct",
        "B_tree_team_efg_pct",
        "A_tree_team_off_tov_pct",
        "B_tree_team_off_tov_pct",
        "A_tree_team_off_orb_pct",
        "B_tree_team_off_orb_pct",
        "matchup_off_vs_def_a",
        "matchup_off_vs_def_b",
    )

    # Source columns used only for derived features (not direct group inputs).
    DERIVED_SOURCE_COLS: tuple[str, ...] = (
        "A_ss_pts_per_game",
        "B_ss_pts_per_game",
        "A_ss_opp_pts_per_game",
        "B_ss_opp_pts_per_game",
        "A_ss_score_std",
        "B_ss_score_std",
    )

    # Domain-specific NaN imputation applied before standardization.
    NAN_IMPUTE_MAP: dict[str, float] = field(default_factory=lambda: {
        "A_conf_close_game_win_rate": 0.5,
        "B_conf_close_game_win_rate": 0.5,
        "diff_conf_close_game_win_rate": 0.0,
    })

    # Number of raw features in Group 6 (used for NaN threshold).
    GROUP_6_NAN_THRESHOLD: int = 6  # >40% of 14 → more than 5

    @property
    def all_continuous_cols(self) -> list[str]:
        """All continuous columns that need standardization."""
        seen: set[str] = set()
        cols: list[str] = []
        for group in (
            self.GROUP_3_COLS,
            self.GROUP_4_COLS,
            self.GROUP_5_COLS,
            self.GROUP_6_RAW_COLS,
            self.GROUP_7_RAW_COLS,
            self.DERIVED_SOURCE_COLS,
        ):
            for c in group:
                if c not in seen:
                    seen.add(c)
                    cols.append(c)
        # Derived features that get standardized.
        for c in ("scoring_overlap", "A_consistency", "B_consistency"):
            if c not in seen:
                seen.add(c)
                cols.append(c)
        return cols


# Module-level singleton for convenience.
FEATURE_CONFIG = FeatureConfig()


# ---------------------------------------------------------------------------
# Feature standardizer
# ---------------------------------------------------------------------------


class FeatureStandardizer:
    """Z-score standardizer fitted on training data only.

    NaN values are excluded from mean/std computation and left as NaN
    after transformation (imputed to 0.0 downstream).
    """

    def __init__(self) -> None:
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}
        self._fitted: bool = False

    def fit(self, df: pd.DataFrame) -> None:
        """Compute per-column mean and std from *df*, ignoring NaN.

        Derived features (scoring_overlap, A/B_consistency) are computed
        on-the-fly so their statistics are included for standardization.
        """
        work = _compute_derived_features(df.copy())
        cols = [c for c in FEATURE_CONFIG.all_continuous_cols if c in work.columns]
        for col in cols:
            vals = work[col].to_numpy(dtype=np.float64)
            self._means[col] = float(np.nanmean(vals))
            std = float(np.nanstd(vals, ddof=0))
            self._stds[col] = std if std > 1e-12 else 1.0
        self._fitted = True
        logger.info("FeatureStandardizer fitted on %d columns.", len(self._means))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply z-score transformation. NaN values remain NaN."""
        if not self._fitted:
            raise RuntimeError("FeatureStandardizer has not been fitted.")
        out = df.copy()
        for col in self._means:
            if col in out.columns:
                out[col] = (out[col] - self._means[col]) / self._stds[col]
        return out

    def get_stats(self) -> dict[str, dict[str, float]]:
        """Serialize statistics for persistence."""
        return {"means": dict(self._means), "stds": dict(self._stds)}

    @classmethod
    def from_stats(cls, stats: dict[str, dict[str, float]]) -> FeatureStandardizer:
        """Reconstruct from serialized statistics."""
        obj = cls()
        obj._means = dict(stats["means"])
        obj._stds = dict(stats["stds"])
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# A/B swap logic
# ---------------------------------------------------------------------------

# Columns where A↔B swap means simple value exchange.
_AB_SWAP_PAIRS: list[tuple[str, str]] = [
    ("cf_prob_a_wins", "cf_prob_b_wins"),
    ("ncf_prob_a_wins", "ncf_prob_b_wins"),
    ("A_elo_k15", "B_elo_k15"),
    ("A_elo_k25", "B_elo_k25"),
    ("A_elo_k35", "B_elo_k35"),
    ("A_seed", "B_seed"),
    ("A_ss_win_rate", "B_ss_win_rate"),
    ("A_ss_pts_per_game", "B_ss_pts_per_game"),
    ("A_ss_opp_pts_per_game", "B_ss_opp_pts_per_game"),
    ("A_ss_margin_avg", "B_ss_margin_avg"),
    ("A_ss_score_std", "B_ss_score_std"),
    ("A_ss_games_played", "B_ss_games_played"),
    ("A_ss_pythagorean_wp", "B_ss_pythagorean_wp"),
    ("A_ss_sos_win_rate", "B_ss_sos_win_rate"),
    ("A_conf_close_game_win_rate", "B_conf_close_game_win_rate"),
    ("A_conf_close_game_count", "B_conf_close_game_count"),
    ("A_conf_reg_season_margin_avg", "B_conf_reg_season_margin_avg"),
    ("A_conf_conf_tourney_games_played", "B_conf_conf_tourney_games_played"),
    ("A_conf_conf_tourney_win_rate", "B_conf_conf_tourney_win_rate"),
    ("A_conf_conf_tourney_margin_avg", "B_conf_conf_tourney_margin_avg"),
    ("A_conf_won_conf_tourney", "B_conf_won_conf_tourney"),
    ("A_conf_conf_tourney_placement", "B_conf_conf_tourney_placement"),
    ("A_conf_conf_standing_rank", "B_conf_conf_standing_rank"),
    ("A_conf_conf_tourney_overperformance", "B_conf_conf_tourney_overperformance"),
    ("A_tree_team_net_rating", "B_tree_team_net_rating"),
    ("A_tree_team_off_rating", "B_tree_team_off_rating"),
    ("A_tree_team_def_rating", "B_tree_team_def_rating"),
    ("A_tree_team_efg_pct", "B_tree_team_efg_pct"),
    ("A_tree_team_off_tov_pct", "B_tree_team_off_tov_pct"),
    ("A_tree_team_off_orb_pct", "B_tree_team_off_orb_pct"),
    ("A_tree_team_possessions_per_game", "B_tree_team_possessions_per_game"),
    ("A_massey_massey_median_rank", "B_massey_massey_median_rank"),
    ("A_massey_massey_mean_rank", "B_massey_massey_mean_rank"),
    ("A_massey_massey_std_rank", "B_massey_massey_std_rank"),
    ("A_massey_massey_n_systems", "B_massey_massey_n_systems"),
    ("matchup_off_vs_def_a", "matchup_off_vs_def_b"),
    # Tree model predictions run from each team's perspective — exchange on swap.
    ("tree_pred_point_diff", "tree_pred_point_diff_reverse"),
    ("tree_pred_point_total", "tree_pred_point_total_reverse"),
    # NCF point-differential predictions — same swap logic as tree predictions.
    ("ncf_pd_predicted_diff", "ncf_pd_predicted_diff_reverse"),
    # POM ordinal ranks — per-team values that exchange on swap.
    ("A_pom_rank", "B_pom_rank"),
]

# Columns that get negated on swap (all diff_* and logit_diff columns).
_NEGATE_ON_SWAP: list[str] = [
    "cf_logit_diff",
    "ncf_logit_diff",
    "elo_diff_k15",
    "elo_diff_k25",
    "elo_diff_k35",
    "seed_diff",
    "diff_ss_win_rate",
    "diff_ss_pts_per_game",
    "diff_ss_margin_avg",
    "diff_ss_pythagorean_wp",
    "diff_ss_sos_win_rate",
    "diff_conf_close_game_win_rate",
    "diff_conf_reg_season_margin_avg",
    "diff_conf_conf_standing_rank",
    "diff_conf_conf_tourney_margin_avg",
    "diff_conf_conf_tourney_overperformance",
    "diff_tree_team_net_rating",
    "diff_tree_team_off_rating",
    "diff_tree_team_def_rating",
    "diff_tree_team_efg_pct",
    "diff_tree_team_off_tov_pct",
    "diff_tree_team_off_orb_pct",
    "diff_tree_team_possessions_per_game",
    "diff_massey_massey_median_rank",
    "diff_massey_massey_mean_rank",
    "diff_pom_rank",
]

# Win probability columns that swap roles (not negated, just exchanged).
_WIN_PROB_SWAP_PAIRS: list[tuple[str, str]] = [
    ("elo_win_prob_k15", "elo_win_prob_k15"),  # 1-p swap handled below
    ("elo_win_prob_k25", "elo_win_prob_k25"),
    ("elo_win_prob_k35", "elo_win_prob_k35"),
]


def _build_swapped_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create a swapped copy of *df* at the raw (pre-standardization) level.

    Swapping exchanges Team A and Team B roles:
    - All A_*/B_* column values are exchanged.
    - All diff_* and logit_diff columns are negated.
    - ELO win probabilities become 1 - p.
    - target_a_wins is flipped (1 → 0, 0 → 1).
    - ctx_gender and tournament_round are unchanged.
    """
    swapped = df.copy()

    # Swap A/B column pairs.
    for a_col, b_col in _AB_SWAP_PAIRS:
        if a_col in swapped.columns and b_col in swapped.columns:
            swapped[a_col], swapped[b_col] = (
                df[b_col].to_numpy().copy(),
                df[a_col].to_numpy().copy(),
            )

    # Negate diff / logit columns.
    for col in _NEGATE_ON_SWAP:
        if col in swapped.columns:
            swapped[col] = -df[col]

    # ELO win probabilities: P(A wins) becomes 1 - P(A wins).
    for col, _ in _WIN_PROB_SWAP_PAIRS:
        if col in swapped.columns:
            swapped[col] = 1.0 - df[col]

    # Flip target.
    if "target_a_wins" in swapped.columns:
        swapped["target_a_wins"] = 1 - df["target_a_wins"]

    return swapped


# ---------------------------------------------------------------------------
# Derived feature computation
# ---------------------------------------------------------------------------


def _compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to *df* (in-place on a copy)."""
    out = df.copy()

    # Scoring overlap: Phi((A_ppg - B_ppg) / max(sqrt(A_std^2 + B_std^2), 0.1))
    ppg_diff = out["A_ss_pts_per_game"] - out["B_ss_pts_per_game"]
    combined_std = np.sqrt(
        out["A_ss_score_std"].to_numpy() ** 2
        + out["B_ss_score_std"].to_numpy() ** 2
    )
    combined_std = np.maximum(combined_std, 0.1)
    out["scoring_overlap"] = norm.cdf(ppg_diff.to_numpy() / combined_std)

    # Consistency ratios.
    a_std = np.maximum(out["A_ss_score_std"].to_numpy(), 0.1)
    b_std = np.maximum(out["B_ss_score_std"].to_numpy(), 0.1)
    out["A_consistency"] = out["A_ss_margin_avg"].to_numpy() / a_std
    out["B_consistency"] = out["B_ss_margin_avg"].to_numpy() / b_std

    return out


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Custom collate that stacks tensors and converts bool masks."""
    keys = batch[0].keys()
    collated: dict[str, torch.Tensor] = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            collated[k] = torch.stack(vals)
        elif isinstance(vals[0], (bool, np.bool_)):
            collated[k] = torch.tensor(vals, dtype=torch.bool)
        elif isinstance(vals[0], (int, np.integer)):
            collated[k] = torch.tensor(vals, dtype=torch.long)
        elif isinstance(vals[0], float):
            collated[k] = torch.tensor(vals, dtype=torch.float32)
        else:
            collated[k] = torch.tensor(vals)
    return collated


class TransformerDataset(Dataset):
    """PyTorch Dataset for the grouped-feature transformer model.

    Eagerly preprocesses all samples at construction time for fast
    ``__getitem__`` access during training.

    Parameters
    ----------
    df:
        Raw Stage 2 DataFrame (a split from ``DataSplitter``).
    standardizer:
        Already-fitted ``FeatureStandardizer``.
    augment:
        If True, include A/B-swapped copies of all samples (doubles length).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        standardizer: FeatureStandardizer,
        augment: bool = False,
    ) -> None:
        cfg = FEATURE_CONFIG
        dfs_to_process = [df]
        if augment:
            dfs_to_process.append(_build_swapped_df(df))

        all_group3: list[torch.Tensor] = []
        all_group4: list[torch.Tensor] = []
        all_group5: list[torch.Tensor] = []
        all_group6: list[torch.Tensor] = []
        all_group7: list[torch.Tensor] = []
        all_group6_use_nan: list[bool] = []
        all_group7_use_nan: list[bool] = []
        all_gender: list[int] = []
        all_round: list[int] = []
        all_target: list[float] = []

        for part_df in dfs_to_process:
            processed = self._process_partition(part_df, standardizer, cfg)
            all_group3.append(processed["group3"])
            all_group4.append(processed["group4"])
            all_group5.append(processed["group5"])
            all_group6.append(processed["group6"])
            all_group7.append(processed["group7"])
            all_group6_use_nan.extend(processed["group6_use_nan"])
            all_group7_use_nan.extend(processed["group7_use_nan"])
            all_gender.extend(processed["gender"])
            all_round.extend(processed["round"])
            all_target.extend(processed["target"])

        self._group3 = torch.cat(all_group3, dim=0)
        self._group4 = torch.cat(all_group4, dim=0)
        self._group5 = torch.cat(all_group5, dim=0)
        self._group6 = torch.cat(all_group6, dim=0)
        self._group7 = torch.cat(all_group7, dim=0)
        self._group6_use_nan = all_group6_use_nan
        self._group7_use_nan = all_group7_use_nan
        self._gender = all_gender
        self._round = all_round
        self._target = all_target

        n_orig = len(df)
        n_total = len(self._target)
        logger.info(
            "TransformerDataset: %d samples (%d original%s).",
            n_total, n_orig,
            f" + {n_total - n_orig} augmented" if augment else "",
        )

    @staticmethod
    def _process_partition(
        df: pd.DataFrame,
        standardizer: FeatureStandardizer,
        cfg: FeatureConfig,
    ) -> dict[str, Any]:
        """Process one partition (original or swapped) into tensors."""
        work = df.copy()

        # 1. Record NaN masks BEFORE any imputation.
        g6_nan_counts = work[list(cfg.GROUP_6_RAW_COLS)].isna().sum(axis=1)
        g7_has_tree = work.get("has_tree_features", pd.Series(0, index=work.index))

        # 2. Apply domain-specific NaN imputation.
        for col, fill_val in cfg.NAN_IMPUTE_MAP.items():
            if col in work.columns:
                work[col] = work[col].fillna(fill_val)

        # 3. Compute derived features on raw (pre-standardization) values.
        work = _compute_derived_features(work)

        # 4. Standardize all continuous features.
        work = standardizer.transform(work)

        # 5. Build NaN indicator columns (binary, NOT standardized) from raw df.
        nan_indicators_g6: dict[str, np.ndarray] = {}
        for ind_name, source_cols in cfg.GROUP_6_NAN_INDICATORS:
            mask = np.zeros(len(df), dtype=np.float32)
            for sc in source_cols:
                if sc in df.columns:
                    mask = np.maximum(mask, df[sc].isna().to_numpy().astype(np.float32))
            nan_indicators_g6[ind_name] = mask

        nan_ind_tree = np.where(
            g7_has_tree.to_numpy() == 0, 1.0, 0.0
        ).astype(np.float32)

        # 6. Replace remaining NaN → 0.0 (post-standardization mean).
        work = work.fillna(0.0)

        # 7. Assemble group tensors.
        # Group 3: 15 raw cols + scoring_overlap = 16
        g3_data = work[list(cfg.GROUP_3_COLS)].to_numpy(dtype=np.float32)
        g3_derived = work["scoring_overlap"].to_numpy(dtype=np.float32).reshape(-1, 1)
        group3 = torch.from_numpy(np.hstack([g3_data, g3_derived]))

        # Group 4: 11 raw cols + A_consistency = 12
        g4_data = work[list(cfg.GROUP_4_COLS)].to_numpy(dtype=np.float32)
        g4_derived = work["A_consistency"].to_numpy(dtype=np.float32).reshape(-1, 1)
        group4 = torch.from_numpy(np.hstack([g4_data, g4_derived]))

        # Group 5: 11 raw cols + B_consistency = 12
        g5_data = work[list(cfg.GROUP_5_COLS)].to_numpy(dtype=np.float32)
        g5_derived = work["B_consistency"].to_numpy(dtype=np.float32).reshape(-1, 1)
        group5 = torch.from_numpy(np.hstack([g5_data, g5_derived]))

        # Group 6: 14 raw cols + 7 NaN indicators = 21
        g6_data = work[list(cfg.GROUP_6_RAW_COLS)].to_numpy(dtype=np.float32)
        g6_nans = np.column_stack(
            [nan_indicators_g6[name] for name, _ in cfg.GROUP_6_NAN_INDICATORS]
        )
        group6 = torch.from_numpy(np.hstack([g6_data, g6_nans]))

        # Group 7: 17 raw cols + 1 NaN indicator = 18
        g7_data = work[list(cfg.GROUP_7_RAW_COLS)].to_numpy(dtype=np.float32)
        group7 = torch.from_numpy(
            np.hstack([g7_data, nan_ind_tree.reshape(-1, 1)])
        )

        # NaN-embedding masks.
        group6_use_nan = (g6_nan_counts > cfg.GROUP_6_NAN_THRESHOLD).tolist()
        group7_use_nan = (g7_has_tree.to_numpy() == 0).tolist()

        # Metadata.
        gender = work["ctx_gender"].astype(int).tolist()
        rnd = work["tournament_round"].astype(int).tolist()
        target = work["target_a_wins"].astype(float).tolist()

        return {
            "group3": group3,
            "group4": group4,
            "group5": group5,
            "group6": group6,
            "group7": group7,
            "group6_use_nan": group6_use_nan,
            "group7_use_nan": group7_use_nan,
            "gender": gender,
            "round": rnd,
            "target": target,
        }

    def __len__(self) -> int:
        return len(self._target)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "gender": self._gender[idx],
            "round": self._round[idx],
            "group3": self._group3[idx],
            "group4": self._group4[idx],
            "group5": self._group5[idx],
            "group6": self._group6[idx],
            "group6_use_nan": self._group6_use_nan[idx],
            "group7": self._group7[idx],
            "group7_use_nan": self._group7_use_nan[idx],
            "target": self._target[idx],
        }
