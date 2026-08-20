import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES, PROCESSED, RESULTS

DATA = PROCESSED / "dataset.parquet"
DROP = {"target", "date", "cell_id"}
# Recent-fire features encode autocorrelation rather than ignition conditions.
HISTORY = {"fire_today", "fire_last_7d", "fire_last_30d"}
TRAIN_END, VALID_END = "2022-12-31", "2023-12-31"

PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "lambda_l2": 5.0,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
}


def top_k_capture(y_true: np.ndarray, scores: np.ndarray, k_pct: float) -> float:
    """Share of actual fire days landing in the top k% highest-risk predictions."""
    n = max(1, int(len(scores) * k_pct / 100))
    idx = np.argsort(scores)[::-1][:n]
    return float(y_true[idx].sum() / max(1, y_true.sum()))


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        **{f"capture_top_{k}pct": top_k_capture(y_true, scores, k) for k in (1, 5, 10)},
    }


def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"{DATA} missing -- run src/build_dataset.py first")

    df = pd.read_parquet(DATA).sort_values("date")
    all_feats = [c for c in df.columns
                 if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]
    weather_feats = [c for c in all_feats if c not in HISTORY]

    tr = df[df["date"] <= TRAIN_END]
    va = df[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    te = df[df["date"] > VALID_END]

    for name, part in (("train", tr), ("valid", va), ("test", te)):
        print(f"{name:>5}: {len(part):>8,} rows  "
              f"{part['date'].min().date()} .. {part['date'].max().date()}  "
              f"pos={part['target'].mean():.4%}")

    ytr, yva, yte = tr["target"].values, va["target"].values, te["target"].values

    def fit(feats: list[str], label: str):
        model = lgb.train(
            PARAMS,
            lgb.Dataset(tr[feats], ytr),
            num_boost_round=3000,
            valid_sets=[lgb.Dataset(va[feats], yva)],
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        pred = model.predict(te[feats], num_iteration=model.best_iteration)
        print(f"\n[{label}] {len(feats)} features, best iteration {model.best_iteration}")
        return model, pred

    full_model, full_pred = fit(all_feats, "full")
    wx_model, wx_pred = fit(weather_feats, "weather_only")

    
    base_rate = yte.mean()
    clim = tr.groupby("month")["target"].mean()
    clim_pred = te["month"].map(clim).fillna(base_rate).values

    metrics = {
        "test_period": f"{te['date'].min().date()} .. {te['date'].max().date()}",
        "test_rows": int(len(te)),
        "test_fire_days": int(yte.sum()),
        "base_rate": float(base_rate),
        "full": {**evaluate(yte, full_pred), "best_iteration": int(full_model.best_iteration),
                 "n_features": len(all_feats)},
        "weather_only": {**evaluate(yte, wx_pred), "best_iteration": int(wx_model.best_iteration),
                         "n_features": len(weather_feats)},
        "climatology_baseline": evaluate(yte, clim_pred),
    }

    cols = ["full", "weather_only", "climatology_baseline"]
    print(f"\n{'':<22}" + "".join(f"{c:>16}" for c in cols))
    for metric, fmt in (("pr_auc", ".4f"), ("roc_auc", ".4f"),
                        ("capture_top_1pct", ".1%"), ("capture_top_5pct", ".1%"),
                        ("capture_top_10pct", ".1%")):
        row = "".join(f"{metrics[c][metric]:>16{fmt}}" for c in cols)
        print(f"{metric:<22}{row}")
    print(f"\nbase rate: {base_rate:.4%}   "
          f"(random capture at top 1% would be 1.0%)")
    print(f"lift over random at top 1%: full={metrics['full']['capture_top_1pct'] / 0.01:.1f}x  "
          f"weather_only={metrics['weather_only']['capture_top_1pct'] / 0.01:.1f}x")

    full_model.save_model(str(PROCESSED / "model.txt"), num_iteration=full_model.best_iteration)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    imp = pd.DataFrame({
        "feature": full_model.feature_name(),
        "gain": full_model.feature_importance("gain"),
    }).sort_values("gain", ascending=False)
    imp.to_csv(RESULTS / "feature_importance.csv", index=False)

    top = imp.head(20)[::-1]
    plt.figure(figsize=(8, 7))
    plt.barh(top["feature"], top["gain"], color="#c1440e")
    plt.xlabel("total gain")
    plt.title("Top 20 features - next-day fire risk, Lebanon")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_importance.png", dpi=150)
    plt.close()

    out = te[["cell_id", "date", "lat", "lon", "target"]].copy()
    out["risk"] = full_pred
    out["risk_weather_only"] = wx_pred
    out.to_parquet(PROCESSED / "test_predictions.parquet", index=False)

    print("\nsaved model.txt, metrics.json, feature_importance.csv/png, test_predictions.parquet")
    print("\ntop 12 features by gain:")
    print(imp.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
