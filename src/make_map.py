import sys
from pathlib import Path

import folium
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CELL, FIGURES, PROCESSED

PRED = PROCESSED / "test_predictions.parquet"


def capture_curve(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each patrol fraction, the share of real fires captured."""
    order = np.argsort(scores)[::-1]
    caught = np.cumsum(y[order]) / max(1, y.sum())
    frac = np.arange(1, len(y) + 1) / len(y)
    return frac, caught


def main() -> None:
    if not PRED.exists():
        raise SystemExit(f"{PRED} missing -- run src/train.py first")
    df = pd.read_parquet(PRED)
    y = df["target"].values

    plt.figure(figsize=(7.5, 5.5))
    for col, label, colour in (("risk", "Model (all features)", "#c1440e"),
                               ("risk_weather_only", "Weather only", "#e08214")):
        frac, caught = capture_curve(y, df[col].values)
        plt.plot(frac * 100, caught * 100, color=colour, lw=2, label=label)
    plt.plot([0, 100], [0, 100], "k--", lw=1, label="Random")
    for k in (1, 5, 10):
        plt.axvline(k, color="grey", ls=":", lw=0.8)
    plt.xscale("log")
    plt.xlim(0.1, 100)
    plt.ylim(0, 100)
    plt.xlabel("Share of cell-days patrolled (%, log scale)")
    plt.ylabel("Share of actual fires caught (%)")
    plt.title("Lebanon next-day fire risk: detection vs patrol effort\n"
              "test period 2024-2025")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / "capture_curve.png", dpi=150)
    plt.close()

    df["month"] = pd.to_datetime(df["date"]).dt.month
    monthly = df.groupby("month").agg(actual=("target", "sum"), mean_risk=("risk", "mean"))
    monthly["expected"] = monthly["mean_risk"] * df.groupby("month").size()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(1, 13)
    ax.bar(x - 0.2, monthly["actual"].reindex(x, fill_value=0), 0.4,
           label="Actual fire cell-days", color="#c1440e")
    ax.bar(x + 0.2, monthly["expected"].reindex(x, fill_value=0), 0.4,
           label="Model expected", color="#7f7f7f")
    ax.set_xticks(x)
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("fire cell-days")
    ax.set_title("Seasonal calibration, test period 2024-2025")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "seasonal_fit.png", dpi=150)
    plt.close()

    cells = df.groupby(["cell_id", "lat", "lon"]).agg(
        mean_risk=("risk", "mean"), fires=("target", "sum")).reset_index()
    norm = colors.Normalize(vmin=cells.mean_risk.min(), vmax=cells.mean_risk.quantile(0.98))
    cmap = cm.get_cmap("YlOrRd") if hasattr(cm, "get_cmap") else plt.get_cmap("YlOrRd")

    m = folium.Map(location=[33.88, 35.88], zoom_start=8, tiles="CartoDB positron")
    for _, r in cells.iterrows():
        folium.Rectangle(
            bounds=[[r.lat - CELL / 2, r.lon - CELL / 2],
                    [r.lat + CELL / 2, r.lon + CELL / 2]],
            color=None, fill=True, fill_opacity=0.65,
            fill_color=colors.to_hex(cmap(norm(r.mean_risk))),
            tooltip=(f"cell {r.cell_id}<br>mean risk {r.mean_risk:.4f}"
                     f"<br>actual fire days {int(r.fires)}"),
        ).add_to(m)
    m.save(str(FIGURES / "risk_map.html"))

    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    sc = ax.scatter(cells.lon, cells.lat, c=cells.mean_risk, cmap="YlOrRd",
                    s=115, marker="s", norm=norm)
    hot = cells.nlargest(8, "mean_risk")
    ax.scatter(hot.lon, hot.lat, facecolors="none", edgecolors="k", s=150, marker="s", lw=1.2)
    plt.colorbar(sc, ax=ax, label="mean predicted next-day fire risk")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("Mean predicted fire risk by cell\nLebanon, 2024-2025 (top 8 outlined)")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(FIGURES / "risk_map_static.png", dpi=150)
    plt.close()

    frac, caught = capture_curve(y, df["risk"].values)
    print(f"wrote 4 figures to {FIGURES}")
    print(f"\ncells: {len(cells)}   test fire cell-days: {int(y.sum())}")
    for k in (1, 5, 10, 20):
        i = int(len(frac) * k / 100)
        print(f"  patrol top {k:>2}% of cell-days -> catch {caught[i]:.1%} of fires")
    print("\nhighest-risk cells:")
    print(hot[["cell_id", "lat", "lon", "mean_risk", "fires"]].to_string(index=False))


if __name__ == "__main__":
    main()
