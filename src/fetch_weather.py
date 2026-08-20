import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CELL, EAST, END_DATE, NORTH, PROCESSED, RAW, SOUTH, START_DATE, WEST

PARAMS = {
    "T2M_MAX": "t2m_max",
    "T2M_MIN": "t2m_min",
    "RH2M": "rh2m",              
    "WS10M_MAX": "ws10m_max",
    "PRECTOTCORR": "precip",
    "ALLSKY_SFC_SW_DWN": "solar",
}
FILL = -999.0       
WORKERS = 6
CACHE = RAW / "power_points"
OUT = PROCESSED / "weather.parquet"
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def build_grid() -> list[dict]:
    """Cell centres on a regular CELL-degree lattice covering the Lebanon bbox."""
    cells, n_lat, n_lon = [], int(round((NORTH - SOUTH) / CELL)), int(round((EAST - WEST) / CELL))
    for i in range(n_lat):
        for j in range(n_lon):
            cells.append({
                "cell_id": f"{i}_{j}",
                "lat": round(SOUTH + (i + 0.5) * CELL, 4),
                "lon": round(WEST + (j + 0.5) * CELL, 4),
            })
    return cells


def fetch_point(cell: dict, retries: int = 4) -> bool:
    path = CACHE / f"{cell['cell_id']}.json"
    if path.exists() and path.stat().st_size > 0:
        return True
    params = {
        "parameters": ",".join(PARAMS),
        "community": "AG",
        "latitude": cell["lat"],
        "longitude": cell["lon"],
        "start": START_DATE.replace("-", ""),
        "end": END_DATE.replace("-", ""),
        "format": "JSON",
    }
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=180)
            if r.status_code == 200:
                payload = r.json()
                payload["cell_id"] = cell["cell_id"]
                payload["grid_lat"], payload["grid_lon"] = cell["lat"], cell["lon"]
                path.write_text(json.dumps(payload), encoding="utf-8")
                return True
            print(f"  ! {cell['cell_id']} HTTP {r.status_code}: {r.text[:80]}", flush=True)
        except (requests.RequestException, json.JSONDecodeError) as exc:
            print(f"  ! {cell['cell_id']} {type(exc).__name__}: {str(exc)[:70]}", flush=True)
        time.sleep(3 * (attempt + 1))
    return False


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    grid = build_grid()
    todo = [c for c in grid if not (CACHE / f"{c['cell_id']}.json").exists()]
    print(f"{len(grid)} cells; {len(grid) - len(todo)} cached, {len(todo)} to fetch "
          f"across {WORKERS} workers", flush=True)

    ok = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_point, c) for c in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            ok += bool(fut.result())
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done (ok={ok})", flush=True)

    frames = []
    for path in sorted(CACHE.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        par = d["properties"]["parameter"]
        df = pd.DataFrame({our: par[power] for power, our in PARAMS.items()})
        df.index.name = "date"
        df = df.reset_index()
        df["cell_id"] = d["cell_id"]
        df["lat"], df["lon"] = d["grid_lat"], d["grid_lon"]
        coords = d["geometry"]["coordinates"]
        df["elevation"] = coords[2] if len(coords) > 2 else 0.0
        frames.append(df)

    if not frames:
        raise SystemExit("No weather fetched -- check network and rerun.")

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], format="%Y%m%d")
    out = out.replace(FILL, pd.NA)
    for col in PARAMS.values():
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.sort_values(["cell_id", "date"]).reset_index(drop=True)
    out.to_parquet(OUT, index=False)

    sea = out.loc[out.elevation <= 0, "cell_id"].nunique()
    print(f"\nWrote {OUT}")
    print(f"  {out.cell_id.nunique()} cells x {out.date.nunique()} days = {len(out):,} rows")
    print(f"  elevation range: {out.elevation.min():.0f} .. {out.elevation.max():.0f} m")
    print(f"  {sea} cells at elevation <= 0 (sea) will be dropped when building the dataset")
    print(f"  missing values per column:\n{out[list(PARAMS.values())].isna().sum().to_string()}")


if __name__ == "__main__":
    main()
