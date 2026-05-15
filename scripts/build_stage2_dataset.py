"""Build the full Stage 2 dataset and save as parquet."""

import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

from src.data_loading import MarchMadnessData  # noqa: E402
from src.features.stage2_dataset_builder import Stage2DatasetBuilder  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> None:
    start = time.time()

    loader = MarchMadnessData()
    loader.load_all_data()
    loader.validate_data()

    builder = Stage2DatasetBuilder(data=loader)
    df = builder.build_dataset()

    # Basic validation
    logger.info("=" * 60)
    logger.info("Dataset shape: %d rows × %d columns", *df.shape)
    logger.info("Seasons: %s", sorted(df["Season"].unique()))
    logger.info("Gender split: M=%d, W=%d", (df["ctx_gender"] == 0).sum(), (df["ctx_gender"] == 1).sum())
    logger.info("Target mean: %.4f", df["target_a_wins"].mean())
    logger.info("NaN summary (columns with any NaN):")
    nan_cols = df.columns[df.isna().any()]
    for col in nan_cols:
        logger.info("  %-50s NaN: %.1f%%", col, df[col].isna().mean() * 100)

    # Save
    builder.save(df, "data/stage2_dataset.parquet")

    elapsed = time.time() - start
    logger.info("Total build time: %.1f minutes", elapsed / 60)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Dataset build failed!")
        sys.exit(1)
