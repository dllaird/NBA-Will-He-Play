"""Fit the compact Will-He-Play GLM on data/dataset/will_he_play.csv and save its weights.

Training rows: model-eligible listings (in_model = 1) at the six checkpoints (at_T24h ... at_T30m),
stacked: a row on the team's latest report at several checkpoints appears once per checkpoint.

  1. checks out-of-sample accuracy: fit 2021-22..2024-25, score 2025-26
  2. refits on every season and writes
       models/will_he_play_glm.json   coefficients + fallback play rates + metrics
       models/player_history.csv      each player's Questionable / Probable record through the data's last season
                                      (career offsets used when scoring a new season)

Usage (from the repository root):  python scripts/fit_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from willheplay.model import LEVELS, NUMERIC, WEIGHTS, design, save_weights  # noqa: E402
from willheplay.pipeline.config import DATASET  # noqa: E402

ANCHORS = ["T24h", "T12h", "T6h", "T3h", "T90m", "T30m"]
HEALTH = ["injury", "illness", "injury_management", "rest"]
USE = ["season", "game_id", "person_id", "team_code", "status", "reason_category", "reason", "trend", "prev_game",
       "played"] + NUMERIC + [f"at_{a}" for a in ANCHORS] + ["in_model"]


def metrics(p, y) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    r = pd.Series(p).rank().values
    n1 = y.sum(); n0 = len(y) - n1
    return {"n": int(len(y)), "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2)), "auc": float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)),
            "accuracy": float(np.mean((p > 0.5) == y))}


def fit(d: pd.DataFrame) -> pd.Series:
    X = design(d)
    res = sm.GLM(d.played.values, X, family=sm.families.Binomial()).fit()
    return res.params


def main() -> None:
    path = DATASET / "will_he_play.csv"
    print("reading", path)
    df = pd.read_csv(path, usecols=USE, dtype={"game_id": str})
    ck = pd.concat([df[df[f"at_{a}"] == 1].assign(anchor=a) for a in ANCHORS], ignore_index=True)
    st = ck[ck.in_model == 1].copy()
    print(f"checkpoint rows: {len(ck):,}  model rows: {len(st):,}")

    tr, te = st[st.season != "2025-26"], st[st.season == "2025-26"]
    b = fit(tr)
    X = design(te)
    p = 1 / (1 + np.exp(-(X.values @ b.reindex(X.columns).values)))
    m_all = metrics(p, te.played.values)
    q = (te.status == "Questionable").values
    m_q = metrics(p[q], te.played.values[q])
    # baseline: each status's training-season play rate
    base = te.status.map(tr.groupby("status").played.mean()).values
    m_base = metrics(base, te.played.values)
    by_ck = {a: metrics(p[(te.anchor == a).values], te.played.values[(te.anchor == a).values]) for a in ANCHORS}
    print("held-out 2025-26 (trained 2021-22..2024-25):")
    print("  all listings :", {k: round(v, 4) for k, v in m_all.items()})
    print("  Questionable :", {k: round(v, 4) for k, v in m_q.items()})
    print("  status-only baseline:", {k: round(v, 4) for k, v in m_base.items()})
    for a, m in by_ck.items():
        print(f"  {a:5s}:", {k: round(v, 4) for k, v in m.items()})

    coef = fit(st)
    # fallback play rates for listings the model does not cover (non-health reasons), by status
    fb = ck[(ck.in_model == 0) & ck.status.isin(["Questionable", "Probable", "Doubtful"])
            & (ck.reason_category != "g_league")].groupby("status").played.mean().round(4).to_dict()
    save_weights(coef, {"trained_on": sorted(st.season.unique()), "n_train": int(len(st)),
                        "fallback_play_rate_non_health": fb,
                        "heldout_2025_26": {"all": m_all, "questionable": m_q, "status_only_baseline": m_base,
                                            "by_checkpoint": by_ck}})
    print("\nweights ->", WEIGHTS)
    print(coef.drop([c for c in coef.index if c.startswith("team_code[")]).round(3).to_string())

    # career Questionable / Probable record per player through the last season in the data
    full = pd.read_csv(path, usecols=["game_id", "person_id", "status", "reason_category", "played"],
                       dtype={"game_id": str})
    full = full[full.reason_category != "g_league"]
    hl = full.reason_category.isin(HEALTH)
    g = full.assign(q=(full.status == "Questionable") & hl, p=(full.status == "Probable") & hl).groupby(
        ["game_id", "person_id"]).agg(q=("q", "max"), p=("p", "max"), played=("played", "max"))
    g = g.astype(int)
    h = pd.DataFrame({"q_listed": g.q, "q_played": g.q * g.played, "p_listed": g.p, "p_played": g.p * g.played})
    h = h.groupby(level="person_id").sum().reset_index()
    hp = WEIGHTS.parent / "player_history.csv"
    h.to_csv(hp, index=False)
    print(f"player history -> {hp}  ({len(h):,} players)")


if __name__ == "__main__":
    main()
