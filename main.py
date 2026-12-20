
import requests
import pandas as pd
from pathlib import Path
import time

BASE_URL = "https://api.openf1.org/v1"
DATA_DIR = Path("data/raw/2024_bahrain")

DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_data(endpoint, params):
    response = requests.get(
        f"{BASE_URL}/{endpoint}",
        params=params,
        timeout=60
    )

    response.raise_for_status()

    return pd.DataFrame(response.json())


sessions = fetch_data(
    "sessions",
    {
        "year": 2024,
        "country_name": "Bahrain",
        "session_name": "Race"
    }
)

if sessions.empty:
    raise ValueError("No matching race session found")

session_key = int(sessions.iloc[0]["session_key"])

print("Session key:", session_key)

sessions.to_csv(DATA_DIR / "sessions.csv", index=False)

endpoints = [
    "drivers",
    "laps",
    "stints",
    "pit",
    "weather",
    "race_control"
]

for endpoint in endpoints:
    time.sleep(2.1)

    print(f"\nFetching {endpoint}...")

    df = fetch_data(
        endpoint,
        {"session_key": session_key}
    )

    df.to_csv(
        DATA_DIR / f"{endpoint}.csv",
        index=False
    )

    print(f"Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")

print("\nData extraction completed successfully")
