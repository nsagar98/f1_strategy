import pandas as pd
import numpy as np


def preprocess_race(race_dir):

    sessions = pd.read_csv(race_dir / "sessions.csv")
    laps = pd.read_csv(race_dir / "laps.csv")
    drivers = pd.read_csv(race_dir / "drivers.csv")
    stints = pd.read_csv(race_dir / "stints.csv")
    pit = pd.read_csv(race_dir / "pit.csv")
    weather = pd.read_csv(race_dir / "weather.csv")

    keys = [
        "session_key",
        "driver_number",
        "lap_number"
    ]

    df = laps[[
        "session_key",
        "driver_number",
        "lap_number",
        "lap_duration",
        "date_start",
        "is_pit_out_lap"
    ]].copy()

    df = df.drop_duplicates()

    df = df.dropna(
        subset=[
            "lap_duration",
            "driver_number",
            "lap_number"
        ]
    )

    df = df[df["lap_duration"] > 0]

    if df.duplicated(keys).any():
        raise ValueError("Conflicting duplicate lap records")

    driver_info = drivers[[
        "session_key",
        "driver_number",
        "name_acronym",
        "full_name",
        "team_name"
    ]].drop_duplicates()

    df = df.merge(
        driver_info,
        on=["session_key", "driver_number"],
        how="left",
        validate="many_to_one"
    )

    stint_rows = []

    for _, stint in stints.iterrows():

        for lap in range(
            int(stint["lap_start"]),
            int(stint["lap_end"]) + 1
        ):

            stint_rows.append({
                "session_key": stint["session_key"],
                "driver_number": stint["driver_number"],
                "lap_number": lap,
                "stint_number": stint["stint_number"],
                "compound": stint["compound"],
                "tyre_age": (
                    stint["tyre_age_at_start"]
                    + lap
                    - stint["lap_start"]
                )
            })

    stint_laps = pd.DataFrame(stint_rows)

    df = df.merge(
        stint_laps,
        on=keys,
        how="left",
        validate="many_to_one"
    )

    pit_laps = pit[keys].drop_duplicates()

    pit_laps["is_pit_lap"] = True

    df = df.merge(
        pit_laps,
        on=keys,
        how="left",
        validate="many_to_one"
    )

    df["is_pit_lap"] = df["is_pit_lap"].eq(True)

    df["is_pit_out_lap"] = df[
        "is_pit_out_lap"
    ].eq(True)

    df["date_start"] = pd.to_datetime(
        df["date_start"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    weather["date"] = pd.to_datetime(
        weather["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    weather_info = weather[[
        "date",
        "air_temperature",
        "track_temperature",
        "humidity",
        "rainfall",
        "wind_speed"
    ]].dropna(subset=["date"])

    df = pd.merge_asof(
        df.dropna(
            subset=["date_start"]
        ).sort_values("date_start"),
        weather_info.sort_values("date"),
        left_on="date_start",
        right_on="date",
        direction="backward",
        tolerance=pd.Timedelta("5min")
    )

    race = sessions.iloc[0]

    df["year"] = int(race["year"])
    df["country"] = race["country_name"]
    df["circuit"] = race["circuit_short_name"]

    df["is_first_lap"] = df["lap_number"].eq(1)

    df = df.sort_values(keys).reset_index(drop=True)

    groups = df.groupby(
        ["session_key", "driver_number"]
    )

    df["previous_lap_time"] = groups[
        "lap_duration"
    ].shift(1)

    df["rolling_avg_3"] = groups[
        "lap_duration"
    ].transform(
        lambda x: x.shift(1).rolling(
            3,
            min_periods=1
        ).mean()
    )

    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["is_normal_lap"] = (
        ~df["is_pit_lap"]
        & ~df["is_pit_out_lap"]
        & ~df["is_first_lap"]
    )

    if df.duplicated(keys).any():
        raise ValueError("Duplicate records after preprocessing")

    return df