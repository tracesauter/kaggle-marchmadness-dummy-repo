"""Build the 2026 inference dataset and copy historical training data.

1. Copies data_old/stage2_dataset.parquet → data/stage2_dataset.parquet
2. Trains Stage 1 models on 2026 regular season for both genders
3. Computes all contextual features for 2026
4. Generates one row per possible matchup from SampleSubmissionStage2.csv
5. Saves data/stage2_inference_2026.parquet with same 123 columns

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      PYTHONPATH=/home/tracesauter/kaggle/marchmadness2026 \
      /home/tracesauter/miniforge3/envs/marchmadness/bin/python \
      scripts/build_2026_inference.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

from src.data_loading import MarchMadnessData  # noqa: E402
from src.features.conference_features import compute_conference_features  # noqa: E402
from src.features.elo import compute_season_elo  # noqa: E402
from src.features.massey import compute_massey_aggregates  # noqa: E402
from src.features.pom_ordinal import compute_pom_ordinal  # noqa: E402
from src.features.season_summary import compute_season_summary  # noqa: E402
from src.features.stage2_dataset_builder import (  # noqa: E402
    _CONF_DIFF_FEATURES,
    _CONF_PER_TEAM_FEATURES,
    _MASSEY_DIFF_FEATURES,
    _MASSEY_PER_TEAM_FEATURES,
    _SUMMARY_DIFF_FEATURES,
    _SUMMARY_PER_TEAM_FEATURES,
    _TREE_CURATED_FEATURES,
    _attach_elo_features,
    _attach_per_team_features,
    _attach_seed_features,
    _attach_tree_curated_features,
    _fill_tree_nans,
    _safe_lookup,
)
from src.models.collaborative_filtering import train_collaborative_filtering  # noqa: E402
from src.models.neural_collaborative_filtering import (  # noqa: E402
    train_neural_collaborative_filtering,
)
from src.models.neural_collaborative_filtering_point_differential import (  # noqa: E402
    train_neural_cf_point_differential,
)
from src.models.tree_ensembles import PointDiffModel, PointTotalModel  # noqa: E402

logger = logging.getLogger(__name__)

OLD_PARQUET = Path("data_old/stage2_dataset.parquet")
NEW_PARQUET = Path("data/stage2_dataset.parquet")
INFERENCE_PARQUET = Path("data/stage2_inference_2026.parquet")
SUBMISSION_CSV = Path("data/SampleSubmissionStage2.csv")

SEASON = 2026


# ---------------------------------------------------------------------------
# Parse matchups from submission file
# ---------------------------------------------------------------------------


def parse_submission_matchups(path: Path) -> pd.DataFrame:
    """Parse SampleSubmissionStage2.csv into (Season, TeamA, TeamB) rows."""
    df = pd.read_csv(path)
    parts = df["ID"].str.split("_", expand=True)
    matchups = pd.DataFrame({
        "Season": parts[0].astype(int),
        "TeamA": parts[1].astype(int),
        "TeamB": parts[2].astype(int),
    })
    matchups = matchups[matchups["Season"] == SEASON].reset_index(drop=True)
    logger.info("Parsed %d matchups for season %d from %s.", len(matchups), SEASON, path)
    return matchups


# ---------------------------------------------------------------------------
# Build inference rows for one gender
# ---------------------------------------------------------------------------


def build_gender_rows(
    gender: str,
    matchups: pd.DataFrame,
    data: MarchMadnessData,
    device: str = "cpu",
) -> list[dict]:
    """Train Stage 1 models and compute features for all matchups of one gender."""
    gender_start = time.time()
    ctx_gender = 0 if gender == "M" else 1

    # Filter matchups to this gender's team ID range
    if gender == "M":
        mask = (matchups["TeamA"] >= 1000) & (matchups["TeamA"] <= 1999)
    else:
        mask = (matchups["TeamA"] >= 3000) & (matchups["TeamA"] <= 3999)
    gender_matchups = matchups[mask].reset_index(drop=True)
    logger.info(
        "%s: %d matchups to process.", gender, len(gender_matchups),
    )

    if gender_matchups.empty:
        return []

    # ---- Stage 1 Models ----
    logger.info("%s: Training collaborative filtering...", gender)
    cf_result = train_collaborative_filtering(
        gender=gender, season=SEASON, data=data, device=device,
    )

    logger.info("%s: Training neural collaborative filtering...", gender)
    ncf_result = train_neural_collaborative_filtering(
        gender=gender, season=SEASON, data=data, device=device,
    )

    logger.info("%s: Training NCF point differential...", gender)
    ncf_pd_result = train_neural_cf_point_differential(
        gender=gender, season=SEASON, data=data, device=device,
    )

    logger.info("%s: Computing ELO ratings...", gender)
    _elo_calc, elo_terminal = compute_season_elo(
        season=SEASON, gender=gender, data=data,
    )

    # Tree ensembles (2026 >= 2003 and 2010, so available for both)
    logger.info("%s: Training tree ensembles...", gender)
    diff_model: PointDiffModel | None = None
    total_model: PointTotalModel | None = None
    tree_team_feats: pd.DataFrame | None = None
    try:
        diff_model = PointDiffModel()
        diff_model.fit_season(season=SEASON, data=data)
        total_model = PointTotalModel()
        total_model.fit_season(season=SEASON, data=data)
        tree_team_feats = diff_model.get_season_team_features()
    except Exception:
        logger.warning("%s: Tree ensemble training failed.", gender, exc_info=True)
        diff_model = None
        total_model = None
        tree_team_feats = None

    # ---- Contextual Features ----
    logger.info("%s: Computing contextual features...", gender)
    conf_feats = compute_conference_features(season=SEASON, gender=gender, data=data)
    compact_feats = compute_season_summary(season=SEASON, gender=gender, data=data)
    massey_feats = compute_massey_aggregates(season=SEASON, gender=gender, data=data)
    pom_feats = compute_pom_ordinal(season=SEASON, gender=gender, data=data)

    seeds_df = data.get_seeds_with_numeric(gender)
    season_seeds = seeds_df[seeds_df["Season"] == SEASON]

    # Index for fast lookups
    elo_idx = elo_terminal.set_index("TeamID")
    conf_idx = conf_feats.set_index("TeamID") if not conf_feats.empty else None
    compact_idx = compact_feats.set_index("TeamID") if not compact_feats.empty else None
    massey_idx = massey_feats.set_index("TeamID") if not massey_feats.empty else None
    pom_idx = pom_feats.set_index("TeamID") if not pom_feats.empty else None
    seed_idx = season_seeds.set_index("TeamID") if not season_seeds.empty else None
    tree_feat_idx = (
        tree_team_feats.set_index("TeamID")
        if tree_team_feats is not None and not tree_team_feats.empty
        else None
    )

    # Determine indicator flags
    has_conf_tourney = (
        conf_idx is not None
        and "conf_tourney_games_played" in conf_idx.columns
        and conf_idx["conf_tourney_games_played"].notna().any()
    )
    has_massey = massey_idx is not None and not massey_idx.empty

    # ---- Build rows ----
    logger.info("%s: Building %d inference rows...", gender, len(gender_matchups))
    rows: list[dict] = []
    for matchup in gender_matchups.itertuples(index=False):
        team_a = int(matchup.TeamA)
        team_b = int(matchup.TeamB)

        row: dict = {
            "Season": SEASON,
            "DayNum": np.nan,
            "TeamA": team_a,
            "TeamB": team_b,
            "target_a_wins": np.nan,
            "ctx_gender": ctx_gender,
            "tournament_round": -1,
        }

        # CF features
        try:
            row.update(cf_result.get_prediction_features(team_a, team_b))
        except (KeyError, ValueError):
            row.update({
                "cf_prob_a_wins": np.nan, "cf_prob_b_wins": np.nan,
                "cf_logit_diff": np.nan,
            })

        # NCF features
        try:
            row.update(ncf_result.get_prediction_features(team_a, team_b))
        except (KeyError, ValueError):
            row.update({
                "ncf_prob_a_wins": np.nan, "ncf_prob_b_wins": np.nan,
                "ncf_logit_diff": np.nan,
            })

        # NCF point-differential features
        try:
            row.update(ncf_pd_result.get_prediction_features(team_a, team_b))
        except (KeyError, ValueError):
            row.update({
                "ncf_pd_predicted_diff": np.nan,
                "ncf_pd_predicted_diff_reverse": np.nan,
                "ncf_pd_predicted_diff_avg": np.nan,
            })

        # ELO features
        _attach_elo_features(row, team_a, team_b, elo_idx)

        # Seed features
        _attach_seed_features(row, team_a, team_b, seed_idx)

        # Conference features
        _attach_per_team_features(
            row, team_a, team_b, conf_idx,
            _CONF_PER_TEAM_FEATURES, _CONF_DIFF_FEATURES, prefix="conf",
        )
        row["has_conf_tourney_features"] = 1 if has_conf_tourney else 0

        # Season summary features
        _attach_per_team_features(
            row, team_a, team_b, compact_idx,
            _SUMMARY_PER_TEAM_FEATURES, _SUMMARY_DIFF_FEATURES, prefix="ss",
        )

        # Tree ensemble features
        if diff_model is not None and total_model is not None:
            try:
                row.update(diff_model.predict_matchup(team_a, team_b))
            except (KeyError, ValueError):
                row.update({
                    "tree_pred_point_diff": np.nan,
                    "tree_pred_point_diff_abs": np.nan,
                    "tree_pred_point_diff_reverse": np.nan,
                })
            try:
                row.update(total_model.predict_matchup(team_a, team_b))
            except (KeyError, ValueError):
                row.update({
                    "tree_pred_point_total": np.nan,
                    "tree_pred_point_total_reverse": np.nan,
                })
            _attach_tree_curated_features(row, team_a, team_b, tree_feat_idx)
            row["has_tree_features"] = 1
        else:
            _fill_tree_nans(row)
            row["has_tree_features"] = 0

        # Massey features
        _attach_per_team_features(
            row, team_a, team_b, massey_idx,
            _MASSEY_PER_TEAM_FEATURES, _MASSEY_DIFF_FEATURES, prefix="massey",
        )
        row["has_massey_features"] = 1 if has_massey else 0

        # NCF PD columns are already added above via get_prediction_features.
        # They're placed at end of row dict but will be reordered later.

        # POM ordinal features
        a_pom = _safe_lookup(pom_idx, team_a, "pom_rank") if pom_idx is not None else np.nan
        b_pom = _safe_lookup(pom_idx, team_b, "pom_rank") if pom_idx is not None else np.nan
        row["A_pom_rank"] = a_pom
        row["B_pom_rank"] = b_pom
        if not np.isnan(a_pom) and not np.isnan(b_pom):
            row["diff_pom_rank"] = a_pom - b_pom
        else:
            row["diff_pom_rank"] = np.nan

        rows.append(row)

    elapsed = time.time() - gender_start
    logger.info("%s: Done — %d rows built in %.1f seconds.", gender, len(rows), elapsed)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    total_start = time.time()

    # Step 1: Copy historical training data
    logger.info("=" * 60)
    logger.info("Step 1: Copying historical training data...")
    if not OLD_PARQUET.exists():
        logger.error("Historical parquet not found at %s!", OLD_PARQUET)
        sys.exit(1)

    shutil.copy2(OLD_PARQUET, NEW_PARQUET)
    train_df = pd.read_parquet(NEW_PARQUET)
    logger.info(
        "Copied %s → %s (%d rows × %d cols).",
        OLD_PARQUET, NEW_PARQUET, *train_df.shape,
    )
    training_columns = list(train_df.columns)
    del train_df  # free memory

    # Step 2: Parse matchups
    logger.info("=" * 60)
    logger.info("Step 2: Parsing submission matchups...")
    matchups = parse_submission_matchups(SUBMISSION_CSV)

    # Step 3: Load data
    logger.info("=" * 60)
    logger.info("Step 3: Loading Kaggle data...")
    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    # Step 4: Build inference rows per gender
    logger.info("=" * 60)
    logger.info("Step 4: Building inference features for 2026...")
    all_rows: list[dict] = []

    for gender in ["M", "W"]:
        rows = build_gender_rows(
            gender=gender, matchups=matchups, data=loader, device="cpu",
        )
        all_rows.extend(rows)

    # Step 5: Assemble DataFrame and align columns
    logger.info("=" * 60)
    logger.info("Step 5: Assembling and aligning columns...")
    df = pd.DataFrame(all_rows)

    # Ensure same columns as training data, in same order
    for col in training_columns:
        if col not in df.columns:
            logger.warning("Missing column '%s' — filling with NaN.", col)
            df[col] = np.nan

    extra_cols = set(df.columns) - set(training_columns)
    if extra_cols:
        logger.warning("Dropping extra columns not in training data: %s", extra_cols)
        df = df.drop(columns=list(extra_cols))

    df = df[training_columns]

    # Step 6: Validation
    logger.info("=" * 60)
    logger.info("Step 6: Validation...")
    logger.info("  Shape: %d rows × %d columns", *df.shape)
    logger.info("  Gender split: M=%d, W=%d",
                (df["ctx_gender"] == 0).sum(), (df["ctx_gender"] == 1).sum())

    # Check NaN rates
    nan_cols = df.columns[df.isna().any()]
    logger.info("  Columns with NaN (%d):", len(nan_cols))
    for col in nan_cols:
        pct = df[col].isna().mean() * 100
        logger.info("    %-50s NaN: %.1f%%", col, pct)

    # Verify column alignment
    assert list(df.columns) == training_columns, "Column mismatch with training data!"
    logger.info("  Column alignment: PASS (matches training data exactly)")

    # Check model features are populated
    cf_nan = df["cf_prob_a_wins"].isna().mean()
    elo_nan = df["A_elo_k25"].isna().mean()
    logger.info("  CF features NaN rate: %.1f%%", cf_nan * 100)
    logger.info("  ELO features NaN rate: %.1f%%", elo_nan * 100)

    # Step 7: Save
    logger.info("=" * 60)
    logger.info("Step 7: Saving...")
    INFERENCE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(INFERENCE_PARQUET, index=False)

    total_elapsed = time.time() - total_start
    logger.info(
        "Done! Saved %s (%d rows × %d cols) in %.1f minutes.",
        INFERENCE_PARQUET, *df.shape, total_elapsed / 60,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Inference dataset build failed!")
        sys.exit(1)
