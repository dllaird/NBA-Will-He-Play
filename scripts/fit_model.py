"""Fit a Will-He-Play model on data/dataset/will_he_play.csv and save it to models/.

  1. Out-of-sample accuracy, rolling forward one season at a time: each test season (2022-23 onward) is
     scored by a model fitted only on earlier seasons, with its penalty C chosen on the last 20% (by date)
     of those training seasons.
  2. The final model: C chosen the same way on all training seasons, then fitted on all of them.

Writes models/<name>.joblib (the model), models/<name>.json (C, training data, accuracy, and the
typical listing per status that the board's explanations compare against) and
models/player_history.csv (career Questionable records, copied from data/dataset/; used by the live board).

Usage (from the repository root):  python scripts/fit_model.py [--model spline|glm]   (default spline)
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from willheplay.model import ARCHS, C_GRID, DEFAULT, HISTORY, fit, predict, reference, save  # noqa: E402
from willheplay.pipeline.config import DATASET  # noqa: E402

FIRST_TEST = "2022-23"


def log_loss(p, y) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y) -> float:
    r = pd.Series(p).rank().values
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(p, y) -> dict:
    return {"n": int(len(y)), "log_loss": round(log_loss(p, y), 4), "brier": round(float(np.mean((p - y) ** 2)), 4),
            "auc": round(auc(p, y), 4), "played_rate": round(float(y.mean()), 4), "mean_p": round(float(p.mean()), 4)}


def choose_C(d: pd.DataFrame, name: str) -> float:
    cut = d.game_date.quantile(0.8)
    a, b = d[d.game_date <= cut], d[d.game_date > cut]
    scores = {C: log_loss(predict(fit(a, C, name), b), b.played.values) for C in C_GRID}
    return min(scores, key=scores.get)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(ARCHS), default=DEFAULT)
    name = ap.parse_args().model
    d = pd.read_csv(DATASET / "will_he_play.csv", dtype={"game_id": str})
    d["game_date"] = pd.to_datetime(d.game_date)
    seasons = sorted(d.season.unique())
    print(f"{len(d):,} training rows, seasons {seasons[0]}..{seasons[-1]}")

    # ---- 1. rolling out-of-sample accuracy
    pred = pd.Series(np.nan, index=d.index)
    base = pd.Series(np.nan, index=d.index)
    by_season = {}
    for s in [s for s in seasons if s >= FIRST_TEST]:
        tr, te = d[d.season < s], d[d.season == s]
        C = choose_C(tr, name)
        pred[te.index] = predict(fit(tr, C, name), te)
        base[te.index] = te.status.map(tr.groupby("status").played.mean()).values
        by_season[s] = {"C": C, **metrics(pred[te.index].values, te.played.values)}
        print(f"  {s}: C={C}  log loss {by_season[s]['log_loss']:.4f}  AUC {by_season[s]['auc']:.4f}", flush=True)
    t = pred.notna()
    y, p, b = d.played[t].values, pred[t].values, base[t].values
    st = d.status[t].values
    accuracy = {"test_seasons": f"{FIRST_TEST}..{seasons[-1]}", "all": metrics(p, y),
                "status_only_baseline": metrics(b, y), "by_season": by_season,
                "by_status": {s: metrics(p[st == s], y[st == s]) for s in ["Probable", "Questionable", "Doubtful"]},
                "by_checkpoint": {c: metrics(p[d.checkpoint[t].values == c], y[d.checkpoint[t].values == c])
                                  for c in ["T24h", "T12h", "T6h", "T3h", "T90m", "T30m"]}}
    bins = pd.cut(p, [0, .02, .1, .25, .4, .6, .75, .9, 1], include_lowest=True)
    accuracy["calibration"] = [{"bin": str(k), "n": int(len(g)), "mean_p": round(float(g.p.mean()), 4),
                                "played": round(float(g.y.mean()), 4)}
                               for k, g in pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True)]
    print("out of sample:", accuracy["all"], "\nstatus only: ", accuracy["status_only_baseline"])

    # ---- 2. final model on every season
    C = choose_C(d, name)
    model = fit(d, C, name)
    meta = {"model": name, "name": ARCHS[name][0], "C": None if name == "status" else C, "seasons": f"{seasons[0]} to {seasons[-1]}",
            "n_train": int(len(d)), "fitted": dt.date.today().isoformat(), "sklearn": sklearn.__version__,
            "reference": reference(d), "accuracy": accuracy}
    save(model, meta, name)
    shutil.copy(DATASET / "player_history.csv", HISTORY)
    print(f"final {name} model: C={C}, {len(d):,} rows -> models/{name}.joblib")


if __name__ == "__main__":
    main()
