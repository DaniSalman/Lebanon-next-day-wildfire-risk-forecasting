import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BBOX, END_DATE, RAW, START_DATE, map_key

SOURCE = "VIIRS_SNPP_SP"   
CHUNK_DAYS = 5             
WORKERS = 12              
CACHE = RAW / "firms_chunks"
OUT = RAW / "fires.csv"


def fetch_chunk(key: str, start: date, retries: int = 3) -> str:
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{key}/{SOURCE}/{BBOX}/{CHUNK_DAYS}/{start.isoformat()}"
    )
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200 and not r.text.startswith("Invalid"):
                return r.text
            print(f"  ! {start}: HTTP {r.status_code} {r.text[:60]!r}")
        except requests.RequestException as exc:
            print(f"  ! {start}: {exc}")
        time.sleep(2 * (attempt + 1))
    return ""


def main() -> None:
    key = map_key()
    CACHE.mkdir(parents=True, exist_ok=True)

    start = date.fromisoformat(START_DATE)
    end = date.fromisoformat(END_DATE)
    chunks, cur = [], start
    while cur <= end:
        chunks.append(cur)
        cur += timedelta(days=CHUNK_DAYS)

    todo = [c for c in chunks
            if not ((CACHE / f"{c.isoformat()}.csv").exists()
                    and (CACHE / f"{c.isoformat()}.csv").stat().st_size > 0)]
    print(f"{len(chunks)} chunks of {CHUNK_DAYS} days: {START_DATE} .. {END_DATE}")
    print(f"{len(chunks) - len(todo)} already cached, {len(todo)} to fetch "
          f"across {WORKERS} workers")

    def worker(chunk_start: date) -> bool:
        text = fetch_chunk(key, chunk_start)
        if text:
            (CACHE / f"{chunk_start.isoformat()}.csv").write_text(text, encoding="utf-8")
            return True
        return False

    fetched = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(worker, c): c for c in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            if fut.result():
                fetched += 1
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done (ok={fetched})", flush=True)

    header, rows = None, []
    for path in sorted(CACHE.glob("*.csv")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) < 2:
            continue
        if header is None:
            header = lines[0]
        rows.extend(lines[1:])

    if header is None:
        raise SystemExit("No data fetched -- check the MAP_KEY and network.")

    seen, unique = set(), []
    for row in rows:
        if row not in seen:
            seen.add(row)
            unique.append(row)

    OUT.write_text("\n".join([header] + unique) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}  ({len(unique)} detections, {len(rows) - len(unique)} dupes dropped)")


if __name__ == "__main__":
    main()
