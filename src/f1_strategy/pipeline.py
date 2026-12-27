import logging
import pandas as pd

from .config import PROCESSED_DIR
from .data_loader import RaceDataLoader
from .preprocessing import preprocess_race

logger = logging.getLogger(__name__)


class RacePipeline:

    def __init__(self):
        self.loader = RaceDataLoader()

    def run(self, years, limit=None):

        all_races = []

        for year in years:

            race_directories = self.loader.download_season(
                year,
                limit=limit
            )

            for race_dir in race_directories:

                logger.info(
                    "Preprocessing race: %s",
                    race_dir.name
                )

                df = preprocess_race(race_dir)

                output_file = (
                    PROCESSED_DIR
                    / f"{year}_{race_dir.name}.parquet"
                )

                df.to_parquet(
                    output_file,
                    index=False
                )

                all_races.append(df)

                logger.info(
                    "Processed %s lap records",
                    len(df)
                )

        if not all_races:
            raise ValueError("No races were processed")

        combined = pd.concat(
            all_races,
            ignore_index=True
        )

        keys = [
            "session_key",
            "driver_number",
            "lap_number"
        ]

        if combined.duplicated(keys).any():
            raise ValueError("Duplicate records in combined dataset")

        output_file = (
            PROCESSED_DIR / "training_dataset.parquet"
        )

        combined.to_parquet(
            output_file,
            index=False
        )

        logger.info(
            "Combined dataset saved: %s",
            output_file
        )

        return combined