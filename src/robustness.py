import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES, PROCESSED, RESULTS

SOUTH_LAT = 33.5

WAR_START, WAR_END = "2023-10-01", "2024-12-31"


def top_k(y: np.ndarray, s: np.ndarray, k: float) -> dict:
   
    n = max(1, int(len(s) * k / 100))
    hits = int(y[np.argsort(s)[::-1][:n]].sum())
    return {
        "flagged": n,
        "fires_found": hits,
        "capture": float(hits / max(1, y.sum())),
        "precision": float(hits / n),
        "false_alarm_rate": float(1 - hits / n),
        "lift": float((hits / n) / max(1e-12, y.mean())),
    }


def top_k_capture(y: np.ndarray, s: np.ndarray, k: float) -> float:
    return top_k(y, s, k)["capture"]


def evaluate(y: np.ndarray, s: np.ndarray) -> dict:
    return {
        "n_rows": int(len(y)),
        "n_fires": int(y.sum()),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        **{f"capture_top_{k}pct": top_k_capture(y, s, k) for k in (1, 5, 10)},
        "operational": {f"top_{k}pct": top_k(y, s, k) for k in (1, 5, 10)},
    }


def main() -> None:
    df = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    df["date"] = pd.to_datetime(df["date"])

    conflict = (
        (df["lat"] < SOUTH_LAT)
        & (df["date"] >= WAR_START)
        & (df["date"] <= WAR_END)
    )
    kept = df[~conflict]

    results = {
        "conflict_window": f"{WAR_START} .. {WAR_END}, lat < {SOUTH_LAT}",
        "full_test": evaluate(df["target"].values, df["risk"].values),
        "conflict_excluded": evaluate(kept["target"].values, kept["risk"].values),
        "excluded_rows": int(conflict.sum()),
        "excluded_fires": int(df.loc[conflict, "target"].sum()),
    }

    print(f"excluded {results['excluded_rows']:,} cell-days "
          f"({results['excluded_fires']} fire days) in the conflict window\n")
    print(f"{'':<20}{'full test':>14}{'conflict excl.':>16}")
    for m, fmt in (("n_fires", ",d"), ("base_rate", ".4%"), ("pr_auc", ".4f"),
                   ("roc_auc", ".4f"), ("capture_top_1pct", ".1%"),
                   ("capture_top_5pct", ".1%"), ("capture_top_10pct", ".1%")):
        a, b = results["full_test"][m], results["conflict_excluded"][m]
        print(f"{m:<20}{a:>14{fmt}}{b:>16{fmt}}")

    for label in ("full_test", "conflict_excluded"):
        r = results[label]
        print(f"\n=== {label}  ({r['n_rows']:,} cell-days, {r['n_fires']} fires, "
              f"base {r['base_rate']:.3%}) ===")
        print(f"{'patrol':>7}{'flagged':>10}{'found':>8}{'precision':>11}"
              f"{'false alarms':>14}{'recall':>9}{'lift':>7}")
        for k in (1, 5, 10):
            t = r["operational"][f"top_{k}pct"]
            print(f"{k:>6}%{t['flagged']:>10,}{t['fires_found']:>8}"
                  f"{t['precision']:>11.2%}{t['false_alarm_rate']:>14.1%}"
                  f"{t['capture']:>9.1%}{t['lift']:>6.1f}x")

    (RESULTS / "robustness.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Figure: south vs rest, by year -- shows the 2024 anomaly plainly.
    ds = pd.read_parquet(PROCESSED / "dataset.parquet")
    ds["year"] = ds["date"].dt.year
    south = ds[ds.lat < SOUTH_LAT].groupby("year")["target"].sum()
    rest = ds[ds.lat >= SOUTH_LAT].groupby("year")["target"].sum()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(south))
    ax.bar(x - 0.2, south.values, 0.4, label=f"South Lebanon (lat < {SOUTH_LAT})", color="#c1440e")
    ax.bar(x + 0.2, rest.values, 0.4, label="Rest of Lebanon", color="#7f7f7f")
    ax.set_xticks(x); ax.set_xticklabels(south.index)
    ax.set_ylabel("fire cell-days")
    ax.set_title("The 2024 anomaly is confined to South Lebanon\n"
                 "consistent with conflict ignitions, not weather")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "conflict_confound.png", dpi=150)
    plt.close()
    print(f"\nwrote {FIGURES / 'conflict_confound.png'} and results/robustness.json")


if __name__ == "__main__":
    main()
