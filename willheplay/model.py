"""The Will-He-Play models: the chance a player listed Probable, Questionable or Doubtful plays.

Every model is a penalised logistic regression on the same inputs (prepare()); they differ in how flexible it is.
Pick one with `server.py --model <name>` / `scripts/fit_model.py --model <name>`; ARCHS lists them.

  spline (default)  cubic splines on the numeric features (hours to tip, recent minutes, listing streak, hours on
                    report, Questionable record, back-to-back, no-recent-minutes flag); one-hot status, trend,
                    reason and previous game; every pairwise interaction among those; a team effect.
  glm               the original compact model: every input enters linearly (numeric features on the log / z
                    scale prepare() gives them), plus status x hours-to-tip and status x recent-minutes, and a
                    team effect.
  status            status alone, unpenalised: the historical play rate of Probable / Questionable / Doubtful.
                    The baseline the others are measured against.

The penalty strength C is chosen on the last 20% of the training seasons (by date). scripts/fit_model.py fits a
model; willheplay.live scores with the one selected by use(). prepare() builds the inputs for both, so fitting and
scoring cannot drift, and explain() works for any model because it only calls predict().
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, SplineTransformer

MODELS = Path(__file__).resolve().parents[1] / "models"
HISTORY = MODELS / "player_history.csv"
DEFAULT = "spline"
_current = {"name": DEFAULT}


def use(name: str) -> None:
    """Select the model live scoring uses (models/<name>.joblib)."""
    if name not in ARCHS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(ARCHS)}")
    _current["name"] = name


def current() -> str:
    return _current["name"]


def model_file(name: str) -> Path:
    return MODELS / f"{name}.joblib"


def meta_file(name: str) -> Path:
    return MODELS / f"{name}.json"

TEAMS = ["ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM",
         "MIA", "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"]
REASONS = {"injury": "injury", "illness": "illness", "injury_management": "injury_management", "rest": "rest",
           "personal_reasons": "personal", "not_with_team": "personal", "health_safety_protocols": "protocols",
           "suspension": "suspension"}                                  # anything else -> "other"
LEVELS = {
    "status": ["Questionable", "Probable", "Doubtful"],
    "trend": ["Unchanged", "Newly listed", "Upgraded", "Downgraded"],
    "reason": ["injury", "illness", "injury_management", "rest", "personal", "protocols", "suspension", "other"],
    "prev_game": ["not_listed", "listed_played", "listed_sat"],
}
NUMERIC = ["log_hours_to_tip", "minutes_z", "minutes_missing", "log_streak", "back_to_back", "log_hours_on_report",
           "q_record"]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from the dataset / live feature columns."""
    x = pd.DataFrame(index=d.index)
    x["status"] = d.status.values
    x["trend"] = d.trend.values
    x["reason"] = d.reason_category.map(REASONS).fillna("other").values
    x["prev_game"] = d.prev_game.values
    x["log_hours_to_tip"] = np.log(np.maximum(d.hours_to_tip.astype(float), 0.5))
    x["minutes_z"] = ((d.min_avg_last10.astype(float) - 20) / 10).fillna(0)
    x["minutes_missing"] = d.min_avg_last10.isna().astype(float)
    x["log_streak"] = np.log1p(d.streak.astype(float))
    x["back_to_back"] = d.back_to_back.astype(float)
    x["log_hours_on_report"] = np.log1p(d.hours_on_report.astype(float))
    # Questionable record, shrunk toward 55% with the weight of 4 listings, on the logit scale
    r = (d.q_played_before + 4 * 0.55) / (d.q_listed_before + 4)
    x["q_record"] = np.log(r / (1 - r))
    x["team_code"] = d.team_code.values
    return x


def _onehot(levels):
    return OneHotEncoder(categories=levels, drop="first", handle_unknown="ignore", sparse_output=False)


def _glm_design(x: pd.DataFrame) -> np.ndarray:
    """GLM columns: status / trend / reason / previous-game / team dummies, the numeric features as they are, and
    status x log_hours_to_tip and status x minutes_z (so how fast the chance moves toward tip depends on status)."""
    cols = {}
    for f, levels in {**LEVELS, "team_code": TEAMS}.items():
        for v in levels[1:]:
            cols[f"{f}[{v}]"] = (x[f] == v).astype(float).values
    for c in NUMERIC:
        cols[c] = x[c].astype(float).values
    for s in LEVELS["status"][1:]:
        cols[f"status[{s}]:log_hours_to_tip"] = cols[f"status[{s}]"] * cols["log_hours_to_tip"]
        cols[f"status[{s}]:minutes_z"] = cols[f"status[{s}]"] * cols["minutes_z"]
    return np.column_stack(list(cols.values()))


def make_glm(C: float):
    return make_pipeline(FunctionTransformer(_glm_design), LogisticRegression(C=C, max_iter=5000))


def _status_design(x: pd.DataFrame) -> np.ndarray:
    return np.column_stack([(x["status"] == v).astype(float).values for v in LEVELS["status"][1:]])


def make_status(C: float):
    """Status dummies only, effectively unpenalised, so the fit is exactly each status's training play rate
    (C is ignored)."""
    return make_pipeline(FunctionTransformer(_status_design), LogisticRegression(C=1e6, max_iter=5000))


def make_spline(C: float):
    onehot = _onehot
    base = ColumnTransformer([
        ("splines", SplineTransformer(n_knots=4, degree=3), NUMERIC),
        ("factors", onehot([LEVELS[c] for c in LEVELS]), list(LEVELS)),
        ("team", onehot([TEAMS]), ["team_code"])])
    n_team = len(TEAMS) - 1                                         # team dummies are the last columns
    pairs = ColumnTransformer([
        ("pairs", PolynomialFeatures(2, interaction_only=True, include_bias=False), slice(0, -n_team)),
        ("team", "passthrough", slice(-n_team, None))])
    return make_pipeline(base, pairs, LogisticRegression(C=C, max_iter=5000))


ARCHS = {
    "spline": ("spline logistic regression", make_spline),
    "glm": ("logistic regression (GLM)", make_glm),
    "status": ("status only (historical play rate)", make_status),
}


def fit(d: pd.DataFrame, C: float, name: str = DEFAULT):
    return ARCHS[name][1](C).fit(prepare(d), d.played.values)


def predict(model, d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(prepare(d))[:, 1]


def save(model, meta: dict, name: str = DEFAULT) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_file(name), compress=3)
    meta_file(name).write_text(json.dumps(meta, indent=1))


_cache: dict = {}


def available() -> list[str]:
    """Models that have been fitted (models/<name>.joblib exists), in ARCHS order."""
    return [n for n in ARCHS if model_file(n).exists()]


def load(name: str | None = None):
    """A fitted model (default: the selected one), cached and reloaded when its file changes."""
    name = name or current()
    f = model_file(name)
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run `python scripts/fit_model.py --model {name}`")
    mtime = f.stat().st_mtime
    if _cache.get(name, {}).get("mtime") != mtime:
        _cache[name] = {"model": joblib.load(f), "meta": json.loads(meta_file(name).read_text()), "mtime": mtime}
    return _cache[name]["model"]


def load_meta(name: str | None = None) -> dict:
    name = name or current()
    load(name)
    return _cache[name]["meta"]


# ------------------------------------------------------------------ explanations
# Each factor is the set of input columns it covers. A player's factor effect is how far his chance moves (on the
# log-odds scale) when that factor is set to the value typical of training listings with the same status.
FACTORS = {
    "minutes": ["min_avg_last10"], "record": ["q_listed_before", "q_played_before"],
    "listing_run": ["streak", "prev_game"], "hours_to_tip": ["hours_to_tip"], "on_report": ["hours_on_report"],
    "trend": ["trend"], "reason": ["reason_category"], "back_to_back": ["back_to_back"], "team": ["team_code"],
}
MIN_EFFECT = 0.15     # log-odds; smaller pushes are not worth mentioning


def reference(d: pd.DataFrame) -> dict:
    """Per status: the play rate and the typical value of every factor column in the training rows.
    The Questionable record's reference is no history (which the model shrinks to the league-wide rate)."""
    out = {}
    for s, g in d.groupby("status"):
        vals = {c: (float(g[c].median()) if g[c].dtype.kind in "fi" else str(g[c].mode().iat[0]))
                for cols in FACTORS.values() for c in cols}
        vals.update(q_listed_before=0, q_played_before=0)
        out[s] = {"play_rate": round(float(g.played.mean()), 4), "values": vals}
    return out


def _dur(h: float) -> str:
    return f"{round(h * 60)} minutes" if h < 1.5 else f"{h:.0f} hours"


def _phrase(f: str, r, up: bool) -> str:
    if f == "minutes":
        return "no recent minutes" if pd.isna(r.min_avg_last10) else f"averages {r.min_avg_last10:.0f} minutes a game lately"
    if f == "record":
        return f"has played {int(r.q_played_before)} of {int(r.q_listed_before)} games when listed Questionable"
    if f == "listing_run":
        if r.streak <= 1:
            return "first game on the injury report"
        last = {"listed_played": "played through it last game", "listed_sat": "sat out last game"}.get(r.prev_game, "")
        return f"listed {int(r.streak)} games in a row" + (f", {last}" if last else "")
    if f == "hours_to_tip":
        return f"still listed {_dur(r.hours_to_tip)} before tip-off"
    if f == "on_report":
        h = r.hours_on_report
        if h < 0.5:
            return "just added to the report"
        if h < 8:
            return f"a late addition, on the report only {_dur(h)}"
        return "on the report since yesterday" if h >= 20 else f"on the report for {_dur(h)}"
    if f == "trend":
        return {"Upgraded": "upgraded today", "Downgraded": "downgraded today", "Newly listed": "newly listed today",
                "Unchanged": "status unchanged today"}[r.trend]
    if f == "reason":
        return {"illness": "listed with an illness", "rest": "listed for rest", "injury": "listed with an injury",
                "injury_management": "listed for injury management", "personal_reasons": "listed for personal reasons",
                "not_with_team": "not with the team", "suspension": "suspended"}.get(r.reason_category, "listed for another reason")
    if f == "back_to_back":
        if not r.back_to_back:
            return "not on a back-to-back"
        return "back-to-back listings are often precautionary" if up else "second night of a back-to-back"
    return "team usually plays through this kind of listing" if up else "team often sits players with this kind of listing"


def explain(model, d: pd.DataFrame, ref: dict, max_factors: int = 3, name: str | None = None) -> list[str]:
    """One short sentence per row: the typical play rate for the status, then the biggest reasons this player is
    above or below it. The status-only model just states the rate."""
    if (name or current()) == "status":
        return [f"{r.status} players have played {ref[r.status]['play_rate']:.0%} of the time since 2021-22. "
                "This option uses the status alone, nothing about the player." for r in d.itertuples(index=False)]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    base = lg(predict(model, d))
    eff = {}
    for f, cols in FACTORS.items():
        x = d.copy()
        for c in cols:
            x[c] = [ref[s]["values"][c] for s in d.status]
        eff[f] = base - lg(predict(model, x))
    p = predict(model, d)
    out = []
    for i, r in enumerate(d.itertuples(index=False)):
        avg = ref[r.status]["play_rate"]
        s = f"{r.status} players play {avg:.0%} of the time."
        if abs(p[i] - avg) < 0.03:
            out.append(s + f" About average for a {r.status} listing.")
            continue
        sign = 1 if p[i] > avg else -1          # explain the direction the shown number actually moved
        reasons = sorted((f for f in FACTORS if sign * eff[f][i] >= MIN_EFFECT), key=lambda f: -sign * eff[f][i])
        word = "Higher" if sign > 0 else "Lower"
        if reasons:
            s += f" {word} because: " + "; ".join(_phrase(f, r, sign > 0) for f in reasons[:max_factors]) + "."
        else:
            s += f" {word} than average, but no single factor stands out."
        out.append(s)
    return out
