import logging
import pandas as pd

from .api_client import OpenF1Client
from .config import RAW_DIR, ENDPOINTS

logger = logging.getLogger(__name__)


class RaceDataLoader:

    def __init__(self):
        self.client = OpenF1Client()

    def get_race_sessions(self, year):

        sessions = self.client.fetch(
            "sessions",
            {
                "year": year,
                "session_name": "Race"
            }
        )

        if sessions.empty:
            return sessions

        return sessions.sort_values(
            "date_start"
        ).reset_index(drop=True)

    def download_race(self, race):

        year = int(race["year"])
        session_key = int(race["session_key"])

        race_dir = RAW_DIR / str(year) / str(session_key)

        race_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame([race]).to_csv(
            race_dir / "sessions.csv",
            index=False
        )

        logger.info(
            "Processing %s - %s",
            year,
            race["country_name"]
        )

        for endpoint in ENDPOINTS:

            file_path = race_dir / f"{endpoint}.csv"

            if file_path.exists() and file_path.stat().st_size > 1:

                logger.info(
                    "Skipping existing file: %s",
                    endpoint
                )

                continue

            df = self.client.fetch(
                endpoint,
                {"session_key": session_key}
            )

            if df.empty:
                raise ValueError(
                    f"No data returned for {endpoint}: {session_key}"
                )

            temp_path = file_path.with_suffix(".tmp")

            df.to_csv(temp_path, index=False)

            temp_path.replace(file_path)

            logger.info(
                "%s: %s records saved",
                endpoint,
                len(df)
            )

        return race_dir

    def download_season(self, year, limit=None):

        sessions = self.get_race_sessions(year)

        if limit is not None:
            sessions = sessions.head(limit)

        race_directories = []

        for _, race in sessions.iterrows():

            race_dir = self.download_race(race)

            race_directories.append(race_dir)

        return race_directories