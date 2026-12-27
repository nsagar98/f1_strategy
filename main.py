import logging

from f1_strategy.config import YEARS
from f1_strategy.pipeline import RacePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():

    pipeline = RacePipeline()

    df = pipeline.run(
    years=YEARS
)

    print("\nDataset shape:", df.shape)

    print("\nNumber of races:")
    print(df["session_key"].nunique())

    print("\nRecords per circuit:")
    print(df.groupby("circuit").size())

    print("\nDataset preview:")
    print(df.head())


if __name__ == "__main__":
    main()