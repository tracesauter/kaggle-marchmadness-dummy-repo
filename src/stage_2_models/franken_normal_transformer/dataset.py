"""Dataset and preprocessing for the Franken-Normal Tabular Transformer.

Provides feature group definitions, z-score standardization with NaN
handling, A/B swap augmentation, and a PyTorch Dataset that produces
batch dictionaries consumed by ``FrankenNormalTransformer``.

Feature groups:
    Group 2 (Matchup Strength): 10 raw + 1 NaN indicator = 11 cols
    Group 3 (Season Performance): 10 raw = 10 cols
    Group 4 (Point Diff Predictions): 3 raw + 1 NaN indicator = 4 cols
    Total numeric_features width: 25

Column ordering within ``numeric_features``:
    [0:11]  Group 2 (matchup strength + NaN indicator)
    [11:21] Group 3 (season performance)
    [21:25] Group 4 (point diff predictions + NaN indicator)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature group column definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureGroupConfig:
    """Column-to-group mapping for the condensed 24-feature set.

    Columns correspond to ``_INCREASED_FEATURE_SET_COLS`` from
    ``benchmark_models.py``, organized into semantic groups.
    """

    # Group 2: Matchup Strength Signals (10 raw features)
    GROUP_2_RAW_COLS: tuple[str, ...] = (
        "cf_logit_diff",
        "ncf_logit_diff",
        "elo_diff_k15",
        "elo_diff_k25",
        "elo_diff_k35",
        "elo_win_prob_k15",
        "elo_win_prob_k25",
        "elo_win_prob_k35",
        "seed_diff",
        "diff_pom_rank",
    )

    # Group 3: Season Performance (10 raw features)
    GROUP_3_RAW_COLS: tuple[str, ...] = (
        "A_ss_margin_avg",
        "B_ss_margin_avg",
        "A_ss_score_std",
        "B_ss_score_std",
        "diff_ss_win_rate",
        "diff_ss_margin_avg",
        "diff_ss_pythagorean_wp",
        "diff_ss_sos_win_rate",
        "diff_conf_close_game_win_rate",
        "diff_conf_reg_season_margin_avg",
    )

    # Group 4: Point Differential Predictions (3 raw features)
    GROUP_4_RAW_COLS: tuple[str, ...] = (
        "tree_pred_point_diff",
        "ncf_pd_predicted_diff",
        "ncf_pd_predicted_diff_reverse",
    )

    # NaN indicator column names (appended to their respective groups).
    NAN_IND_DIFF_POM_RANK: str = "nan_ind_diff_pom_rank"
    NAN_IND_TREE_PRED: str = "nan_ind_tree_pred_point_diff"

    # Domain-specific NaN imputation applied before standardization.
    NAN_IMPUTE_MAP: dict[str, float] = field(default_factory=lambda: {
        "diff_conf_close_game_win_rate": 0.0,
    })

    @property
    def all_raw_cols(self) -> list[str]:
        """All raw continuous columns needing standardization."""
        seen: set[str] = set()
        cols: list[str] = []
        for group in (
            self.GROUP_2_RAW_COLS,
            self.GROUP_3_RAW_COLS,
            self.GROUP_4_RAW_COLS,
        ):
            for c in group:
                if c not in seen:
                    seen.add(c)
                    cols.append(c)
        return cols


# Module-level singleton.
FEATURE_CONFIG = FeatureGroupConfig()


# ---------------------------------------------------------------------------
# A/B swap logic
# ---------------------------------------------------------------------------

# Columns where A<->B swap means value exchange.
_AB_SWAP_PAIRS: list[tuple[str, str]] = [
    ("A_ss_margin_avg", "B_ss_margin_avg"),
    ("A_ss_score_std", "B_ss_score_std"),
    ("ncf_pd_predicted_diff", "ncf_pd_predicted_diff_reverse"),
]

# Columns that get negated on swap.
_NEGATE_ON_SWAP: list[str] = [
    "cf_logit_diff",
    "ncf_logit_diff",
    "elo_diff_k15",
    "elo_diff_k25",
    "elo_diff_k35",
    "seed_diff",
    "diff_ss_win_rate",
    "diff_ss_margin_avg",
    "diff_ss_pythagorean_wp",
    "diff_ss_sos_win_rate",
    "diff_conf_close_game_win_rate",
    "diff_conf_reg_season_margin_avg",
    "diff_pom_rank",
    "tree_pred_point_diff",
]

# Win probability columns: P(A wins) becomes 1 - P(A wins).
_WIN_PROB_COLS: list[str] = [
    "elo_win_prob_k15",
    "elo_win_prob_k25",
    "elo_win_prob_k35",
]


def _build_swapped_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create a swapped copy of *df* at the raw (pre-standardization) level.

    Swapping exchanges Team A and Team B roles:
    - A_*/B_* column values are exchanged.
    - diff_* and logit_diff columns are negated.
    - ELO win probabilities become 1 - p.
    - point_diff is negated.
    - target_a_wins is flipped.
    - ctx_gender is unchanged.
    """
    swapped = df.copy()

    for a_col, b_col in _AB_SWAP_PAIRS:
        if a_col in swapped.columns and b_col in swapped.columns:
            swapped[a_col], swapped[b_col] = (
                df[b_col].to_numpy().copy(),
                df[a_col].to_numpy().copy(),
            )

    for col in _NEGATE_ON_SWAP:
        if col in swapped.columns:
            swapped[col] = -df[col]

    for col in _WIN_PROB_COLS:
        if col in swapped.columns:
            swapped[col] = 1.0 - df[col]

    if "target_a_wins" in swapped.columns:
        swapped["target_a_wins"] = 1 - df["target_a_wins"]

    if "point_diff" in swapped.columns:
        swapped["point_diff"] = -df["point_diff"]

    return swapped


# ---------------------------------------------------------------------------
# Feature preprocessor
# ---------------------------------------------------------------------------


class FeaturePreprocessor:
    """NaN imputation + z-score standardization for the condensed feature set.

    Fit on training data, then apply consistently to validation / test.
    Adds NaN indicator columns for ``diff_pom_rank`` and
    ``tree_pred_point_diff``.

    Attributes
    ----------
    numeric_dim : int
        Total width of the numeric_features tensor (available after fit).
    """

    def __init__(self) -> None:
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}
        self._col_medians: dict[str, float] = {}
        self._fitted: bool = False
        self.numeric_dim: int = 0

    def fit(self, df: pd.DataFrame) -> None:
        """Compute statistics from training data (ignoring NaN)."""
        cfg = FEATURE_CONFIG
        for col in cfg.all_raw_cols:
            if col not in df.columns:
                continue
            vals = df[col].to_numpy(dtype=np.float64)
            self._col_medians[col] = float(np.nanmedian(vals))
            self._means[col] = float(np.nanmean(vals))
            std = float(np.nanstd(vals, ddof=0))
            self._stds[col] = std if std > 1e-12 else 1.0

        # numeric_features: Group2(11) + Group3(10) + Group4(4) = 25
        self.numeric_dim = len(cfg.GROUP_2_RAW_COLS) + 1 + \
            len(cfg.GROUP_3_RAW_COLS) + len(cfg.GROUP_4_RAW_COLS) + 1
        self._fitted = True
        logger.info(
            "FeaturePreprocessor fitted: %d raw cols, numeric_dim=%d",
            len(self._means), self.numeric_dim,
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply imputation + standardization. Returns a copy."""
        if not self._fitted:
            raise RuntimeError("FeaturePreprocessor has not been fitted.")
        cfg = FEATURE_CONFIG
        out = df.copy()

        # Domain-specific imputation.
        for col, fill_val in cfg.NAN_IMPUTE_MAP.items():
            if col in out.columns:
                out[col] = out[col].fillna(fill_val)

        # Median imputation + z-score for all raw columns.
        for col in cfg.all_raw_cols:
            if col not in out.columns:
                continue
            median = self._col_medians.get(col, 0.0)
            out[col] = out[col].fillna(median)
            mean = self._means.get(col, 0.0)
            std = self._stds.get(col, 1.0)
            out[col] = (out[col] - mean) / std

        return out

    def get_stats(self) -> dict[str, Any]:
        """Serialize for reproducible inference."""
        return {
            "means": dict(self._means),
            "stds": dict(self._stds),
            "col_medians": dict(self._col_medians),
            "numeric_dim": self.numeric_dim,
        }

    @classmethod
    def from_stats(cls, stats: dict[str, Any]) -> FeaturePreprocessor:
        """Reconstruct from serialized statistics."""
        obj = cls()
        obj._means = dict(stats["means"])
        obj._stds = dict(stats["stds"])
        obj._col_medians = dict(stats["col_medians"])
        obj.numeric_dim = stats["numeric_dim"]
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Custom collate that stacks tensors and converts scalar types."""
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


class FrankenTransformerDataset(Dataset):
    """PyTorch Dataset for the Franken-Normal Tabular Transformer.

    Eagerly preprocesses all samples at construction time for fast
    ``__getitem__`` access during training.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Stage 2 DataFrame (must include ``point_diff`` column).
    preprocessor : FeaturePreprocessor
        Already-fitted preprocessor.
    augment : bool
        If True, include A/B-swapped copies (doubles length).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessor: FeaturePreprocessor,
        augment: bool = False,
    ) -> None:
        cfg = FEATURE_CONFIG
        dfs_to_process = [df]
        if augment:
            dfs_to_process.append(_build_swapped_df(df))

        all_numeric: list[torch.Tensor] = []
        all_group4_use_nan: list[bool] = []
        all_gender: list[int] = []
        all_target_diff: list[float] = []
        all_target_wins: list[float] = []

        for part_df in dfs_to_process:
            processed = self._process_partition(part_df, preprocessor, cfg)
            all_numeric.append(processed["numeric_features"])
            all_group4_use_nan.extend(processed["group4_use_nan"])
            all_gender.extend(processed["gender"])
            all_target_diff.extend(processed["target_diff"])
            all_target_wins.extend(processed["target_wins"])

        self._numeric = torch.cat(all_numeric, dim=0)
        self._group4_use_nan = all_group4_use_nan
        self._gender = all_gender
        self._target_diff = all_target_diff
        self._target_wins = all_target_wins

        n_orig = len(df)
        n_total = len(self._target_diff)
        logger.info(
            "FrankenTransformerDataset: %d samples (%d original%s).",
            n_total, n_orig,
            f" + {n_total - n_orig} augmented" if augment else "",
        )

    @staticmethod
    def _process_partition(
        df: pd.DataFrame,
        preprocessor: FeaturePreprocessor,
        cfg: FeatureGroupConfig,
    ) -> dict[str, Any]:
        """Process one partition (original or swapped) into tensors."""
        raw_df = df  # keep reference for NaN detection

        # Record NaN masks BEFORE imputation.
        pom_is_nan = raw_df["diff_pom_rank"].isna().to_numpy().astype(
            np.float32,
        ) if "diff_pom_rank" in raw_df.columns else np.zeros(
            len(raw_df), dtype=np.float32,
        )
        tree_is_nan = raw_df["tree_pred_point_diff"].isna().to_numpy().astype(
            np.float32,
        ) if "tree_pred_point_diff" in raw_df.columns else np.ones(
            len(raw_df), dtype=np.float32,
        )

        # Also check has_tree_features if available.
        if "has_tree_features" in raw_df.columns:
            has_tree = raw_df["has_tree_features"].to_numpy()
            tree_is_nan = np.where(has_tree == 0, 1.0, tree_is_nan).astype(
                np.float32,
            )

        # Apply imputation + standardization.
        work = preprocessor.transform(raw_df)

        # Replace remaining NaN with 0.0 (post-standardization mean).
        for col in cfg.all_raw_cols:
            if col in work.columns:
                work[col] = work[col].fillna(0.0)

        # Assemble numeric_features tensor: [Group2(11), Group3(10), Group4(4)].
        # Group 2: 10 raw cols + nan_ind_diff_pom_rank
        g2_data = work[list(cfg.GROUP_2_RAW_COLS)].to_numpy(dtype=np.float32)
        g2 = np.hstack([g2_data, pom_is_nan.reshape(-1, 1)])  # (N, 11)

        # Group 3: 10 raw cols
        g3 = work[list(cfg.GROUP_3_RAW_COLS)].to_numpy(dtype=np.float32)  # (N, 10)

        # Group 4: 3 raw cols + nan_ind_tree_pred
        g4_data = work[list(cfg.GROUP_4_RAW_COLS)].to_numpy(dtype=np.float32)
        g4 = np.hstack([g4_data, tree_is_nan.reshape(-1, 1)])  # (N, 4)

        numeric_features = torch.from_numpy(
            np.hstack([g2, g3, g4]),
        )  # (N, 25)

        # Group 4 NaN embedding mask: use NaN embedding when tree features
        # are unavailable.
        group4_use_nan = (tree_is_nan > 0.5).tolist()

        # Metadata and targets.
        gender = work["ctx_gender"].astype(int).tolist()
        target_diff = df["point_diff"].astype(float).tolist()
        target_wins = df["target_a_wins"].astype(float).tolist()

        return {
            "numeric_features": numeric_features,
            "group4_use_nan": group4_use_nan,
            "gender": gender,
            "target_diff": target_diff,
            "target_wins": target_wins,
        }

    def __len__(self) -> int:
        return len(self._target_diff)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "gender": self._gender[idx],
            "numeric_features": self._numeric[idx],
            "group4_use_nan": self._group4_use_nan[idx],
            "target_diff": self._target_diff[idx],
            "target_wins": self._target_wins[idx],
        }
