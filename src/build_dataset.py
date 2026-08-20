import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CELL, END_DATE, PROCESSED, RAW, SOUTH, START_DATE, WEST

WEATHER = PROCESSED / "weather.parquet"
FIRES = RAW / "fires.csv"
OUT = PROCESSED / "dataset.parquet"

WINDOWS = [7, 14, 30]   # rolling windows (days) for accumulated dryness


def vapour_pressure_deficit(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    
    sat = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return sat * (1.0 - rh_pct / 100.0)


def load_fires() -> pd.DataFrame:
    fires = pd.read_csv(FIRES)
    before = len(fires)

   
    fires = fires[fires["type"] == 0]
    fires = fires[fires["confidence"].isin(["n", "h"])]

    fires["date"] = pd.to_datetime(fires["acq_date"])
    fires = fires[(fires["date"] >= START_DATE) & (fires["date"] <= END_DATE)]
    fires["cell_i"] = np.floor((fires["latitude"] - SOUTH) / CELL).astype(int)
    fires["cell_j"] = np.floor((fires["longitude"] - WEST) / CELL).astype(int)
    fires["cell_id"] = fires["cell_i"].astype(str) + "_" + fires["cell_j"].astype(str)

    print(f"fires: {before:,} raw -> {len(fires):,} after type/confidence/date filter")
    return fires


def main() -> None:
    for path, script in ((WEATHER, "fetch_weather"), (FIRES, "fetch_fires")):
        if not path.exists():
            raise SystemExit(f"{path} missing -- run src/{script}.py first")

    wx = pd.read_parquet(WEATHER)
    wx["date"] = pd.to_datetime(wx["date"])

    sea = wx.loc[wx["elevation"] <= 0, "cell_id"].unique()
    wx = wx[~wx["cell_id"].isin(sea)].copy()
    print(f"weather: {wx['cell_id'].nunique()} land cells "
          f"({len(sea)} sea cells dropped) x {wx['date'].nunique()} days")

    fires = load_fires()
    fire_days = fires.groupby(["cell_id", "date"]).size().rename("n_detections").reset_index()
    fire_days["fire_today"] = 1
    on_grid = fire_days["cell_id"].isin(set(wx["cell_id"]))
    print(f"  {(~on_grid).sum():,} fire cell-days fall on sea/out-of-grid cells and are dropped")

    df = wx.sort_values(["cell_id", "date"]).reset_index(drop=True)
    df = df.merge(fire_days.loc[on_grid, ["cell_id", "date", "fire_today"]],
                  on=["cell_id", "date"], how="left")
    df["fire_today"] = df["fire_today"].fillna(0).astype(int)

    df["vpd"] = vapour_pressure_deficit(df["t2m_max"], df["rh2m"])

    grp = df.groupby("cell_id", sort=False)

    df["target"] = grp["fire_today"].shift(-1)

    for w in WINDOWS:
        df[f"precip_sum_{w}d"] = grp["precip"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).sum())
        df[f"vpd_mean_{w}d"] = grp["vpd"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean())
        df[f"tmax_mean_{w}d"] = grp["t2m_max"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean())
        df[f"rh_mean_{w}d"] = grp["rh2m"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean())

    wet = df["precip"] > 1.0
    streak = wet.groupby(df["cell_id"]).cumsum()
    df["dry_days"] = df.groupby([df["cell_id"], streak]).cumcount()
    df.loc[wet, "dry_days"] = 0

    df["fire_last_7d"] = grp["fire_today"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    df["fire_last_30d"] = grp["fire_today"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=1).sum())

    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month

    # Final row per cell has no next-day label; rolling windows need warm-up.
    df = df.dropna(subset=["target"])
    df = df[df["date"] >= df["date"].min() + pd.Timedelta(days=max(WINDOWS))]
    df["target"] = df["target"].astype(int)
    df = df.dropna(subset=["t2m_max", "rh2m", "precip", "ws10m_max"])

    df.to_parquet(OUT, index=False)

    print(f"\nWrote {OUT}")
    print(f"  {len(df):,} cell-days, {df['cell_id'].nunique()} cells")
    print(f"  {df['date'].min().date()} .. {df['date'].max().date()}")
    print(f"  positive rate: {df['target'].mean():.4%}  "
          f"({int(df['target'].sum()):,} fire cell-days)")
    print(f"  fires by year:\n{df.groupby(df['date'].dt.year)['target'].sum().to_string()}")


if __name__ == "__main__":
    main()
