"""The compact Will-He-Play model: design matrix, prediction and weight I/O.

    logit P(play) = status * log_hours_to_tip + status * minutes_z + trend + log_streak + reason
                  + minutes_missing + back_to_back + log_hours_on_report + q_record + p_record
                  + prev_game + team

Reference levels: status Questionable, trend Unchanged, reason injury, prev_game not_listed, team ATL.
The same `design()` is used to fit (scripts/fit_model.py) and to score (app.py), so the two cannot drift.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "will_he_play_glm.json"
TEAMS = ["ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM",
         "MIA", "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"]
LEVELS = {
    "status": ["Questionable", "Probable", "Doubtful"],
    "trend": ["Unchanged", "Newly listed", "Upgraded", "Downgraded"],
    "reason": ["injury", "illness", "injury_management", "rest"],
    "prev_game": ["not_listed", "listed_played", "listed_sat"],
    "team_code": TEAMS,
}
NUMERIC = ["log_hours_to_tip", "minutes_z", "log_streak", "minutes_missing", "back_to_back", "log_hours_on_report",
           "q_record", "p_record"]


def design(d: pd.DataFrame) -> pd.DataFrame:
    """Model matrix with fixed, named columns (dummy coding against the first level of each factor)."""
    X = pd.DataFrame(index=d.index)
    X["intercept"] = 1.0
    dummies = {}
    for f, lv in LEVELS.items():
        for v in lv[1:]:
            col = f"{f}[{v}]"
            dummies[col] = (d[f] == v).astype(float)
            X[col] = dummies[col]
    for c in NUMERIC:
        X[c] = d[c].astype(float)
    for s in LEVELS["status"][1:]:
        X[f"status[{s}]:log_hours_to_tip"] = dummies[f"status[{s}]"] * X.log_hours_to_tip
        X[f"status[{s}]:minutes_z"] = dummies[f"status[{s}]"] * X.minutes_z
    return X


def save_weights(coef: pd.Series, extra: dict, path: Path = WEIGHTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"coefficients": {k: float(v) for k, v in coef.items()}, "levels": LEVELS,
                                "numeric": NUMERIC, **extra}, indent=1))


def load_weights(path: Path = WEIGHTS) -> dict:
    return json.loads(path.read_text())


def predict(d: pd.DataFrame, w: dict) -> np.ndarray:
    X = design(d)
    b = pd.Series(w["coefficients"]).reindex(X.columns).fillna(0.0)
    return 1 / (1 + np.exp(-(X.values @ b.values)))
