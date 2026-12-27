from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

BASE_URL = "https://api.openf1.org/v1"

REQUEST_TIMEOUT = 60
REQUEST_DELAY = 2.2
MAX_RETRIES = 5

YEARS = [2024]

ENDPOINTS = [
    "drivers",
    "laps",
    "stints",
    "pit",
    "weather",
    "race_control"
]

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)