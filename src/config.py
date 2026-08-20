import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

for _d in (RAW, PROCESSED, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# Lebanon bounding box (west, south, east, north)
WEST, SOUTH, EAST, NORTH = 35.10, 33.05, 36.65, 34.70
BBOX = f"{WEST},{SOUTH},{EAST},{NORTH}"

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

CELL = 0.1


def map_key() -> str:
    """Read the FIRMS key from the environment or the gitignored .env file."""
    key = os.environ.get("FIRMS_MAP_KEY")
    if key:
        return key.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("FIRMS_MAP_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit(
        "No FIRMS_MAP_KEY found. Get one free at "
        "https://firms.modaps.eosdis.nasa.gov/api/map_key/ and put it in .env"
    )
