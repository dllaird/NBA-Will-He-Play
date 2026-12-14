"""Live board: fetch today's injury reports and score every player listed Probable, Questionable or Doubtful.

update(date) does, for the season containing `date`:
  1. schedule, game logs and player list from stats.nba.com (this season + last season, cached)
  2. injury-report PDFs: the last report of each earlier game day (for listing streaks and records)
     and every 15-minute report of `date`
  3. parse and match rows to games, teams and players
  4. build the model's features (willheplay.dataset.features), adding each player's career Questionable record
     from models/player_history.csv
  5. write data/live/board_<date>.json for the web app (server.py)

Who is on the board: every player whose latest status for a game that day is Probable, Questionable or Doubtful
(G League assignments excluded), with the model's chance he plays. Players listed only Out are left off. Players
who were listed earlier that day but were later upgraded to Available or dropped from the report stay on the board,
marked as upgraded, at the bottom of their team; those later ruled Out stay too, marked as downgraded, at the top.
After a game ends each player shows whether he played. Everything is cached under data/live/.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import threading
import time
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .dataset import MODEL_STATUSES, features
from .model import ARCHS, HISTORY, available, current, explain, load, load_meta, predict
from .pipeline.config import DATA, REPORT_BASE_URL, USER_AGENT
from .pipeline.download_reports import quarter_name
from .pipeline.listings import TEAM_NAMES, _k, classify_reason, name_key, name_key_compact
from .pipeline.util import RateLimiter, atomic_write_bytes

ET = ZoneInfo("America/New_York")
LIVE = DATA / "live"
STATUS_FILE = LIVE / "update_status.json"
_rl_rep, _rl_nba = RateLimiter(1.0), RateLimiter(1.6)
_lock = threading.Lock()


def today_et() -> str:
    return dt.datetime.now(ET).date().isoformat()


def season_of(date: str) -> str:
    d = dt.date.fromisoformat(date)
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def prior_season(season: str) -> str:
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[-2:]}"


def _et_clock(ts) -> str:
    return pd.Timestamp(ts).tz_convert(ET).strftime("%I:%M %p").lstrip("0")


# ------------------------------------------------------------------ status file
def read_status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _write_status(**kw) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    s = read_status()
    s.update(kw)
    STATUS_FILE.write_text(json.dumps(s, indent=1))


# ------------------------------------------------------------------ stats.nba.com
def _nba(factory, name: str, refresh: bool) -> dict:
    p = LIVE / "nba" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf-8"))
    _rl_nba.wait()
    d = factory().get_dict()
    p.write_text(json.dumps(d), encoding="utf-8")
    return d


def _rs(d: dict, i: int = 0) -> pd.DataFrame:
    rs = d.get("resultSets") or d.get("resultSet")
    rs = [rs] if isinstance(rs, dict) else rs
    return pd.DataFrame(rs[i]["rowSet"], columns=rs[i]["headers"])


def _schedule_json(season: str, refresh: bool) -> dict:
    from nba_api.stats.endpoints import scheduleleaguev2
    return _nba(lambda: scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=90), f"schedule_{season}", refresh)


def _schedule(season: str, refresh: bool = True) -> pd.DataFrame:
    sd = _schedule_json(season, refresh)
    rows = []
    for gd in sd["leagueSchedule"]["gameDates"]:
        for g in gd["games"]:
            if not g["gameId"].startswith("002"):
                continue
            h, a = g["homeTeam"], g["awayTeam"]
            rows.append({"game_id": g["gameId"], "tip_time_utc": g["gameDateTimeUTC"], "game_status": g["gameStatus"],
                         "status_text": g.get("gameStatusText", ""), "home": h["teamTricode"], "away": a["teamTricode"],
                         "home_id": h["teamId"], "away_id": a["teamId"],
                         "home_name": h["teamName"], "away_name": a["teamName"],     # nicknames: "Lakers"
                         "home_score": h.get("score"), "away_score": a.get("score")})
    g = pd.DataFrame(rows)
    g["tip_time_utc"] = pd.to_datetime(g.tip_time_utc, utc=True)
    g["game_date"] = g.tip_time_utc.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    g["season"] = season
    return g


def _gamelogs(season: str, refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    from nba_api.stats.endpoints import leaguegamelog
    pl = _rs(_nba(lambda: leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation="P", timeout=90),
                  f"gamelog_P_{season}", refresh))
    tl = _rs(_nba(lambda: leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation="T", timeout=90),
                  f"gamelog_T_{season}", refresh))
    return pl[pl.GAME_ID.str.startswith("002")], tl[tl.GAME_ID.str.startswith("002")]


def _players(season: str, refresh: bool) -> pd.DataFrame:
    from nba_api.stats.endpoints import commonallplayers
    return _rs(_nba(lambda: commonallplayers.CommonAllPlayers(season=season, is_only_current_season=1, timeout=90),
                    f"allplayers_{season}", refresh))


# ------------------------------------------------------------------ injury reports
def _fetch_reports(games: pd.DataFrame, date: str) -> dict:
    rep_dir, log = LIVE / "reports", LIVE / "reports_log.csv"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fields = ["filename", "slot_et", "http_status", "last_modified_utc"]
    done = {}
    if log.exists():
        with log.open(newline="", encoding="utf-8") as f:
            done = {r["filename"]: r for r in csv.DictReader(f)}
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/pdf"})

    def slot(d: dt.date, h: int, m: int) -> str:
        fn = quarter_name(d, h, m)
        t = dt.datetime(d.year, d.month, d.day, h, m, tzinfo=ET)
        if fn in done and done[fn]["http_status"] in ("200", "403", "404"):
            return done[fn]["http_status"]
        if t > dt.datetime.now(ET):
            return "future"
        _rl_rep.wait()
        try:
            r = s.get(REPORT_BASE_URL + fn, timeout=60)
        except requests.RequestException:
            return "error"
        row = {"filename": fn, "slot_et": t.isoformat(), "http_status": str(r.status_code), "last_modified_utc": ""}
        if row["http_status"] == "200" and r.content.startswith(b"%PDF"):
            atomic_write_bytes(rep_dir / fn, r.content)
            lm = r.headers.get("Last-Modified", "")
            row["last_modified_utc"] = parsedate_to_datetime(lm).astimezone(dt.timezone.utc).isoformat() if lm else ""
        elif row["http_status"] == "200":
            row["http_status"] = "200-notpdf"
        # a slot can return 403/404 until its report is published: only treat that as final after an hour
        final_missing = row["http_status"] in ("403", "404") and t < dt.datetime.now(ET) - dt.timedelta(hours=1)
        if row["http_status"] == "200" or final_missing:
            new = not log.exists()
            with log.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new:
                    w.writeheader()
                w.writerow(row)
            done[fn] = row
        return row["http_status"]

    d0 = dt.date.fromisoformat(date)
    first_tip = games.groupby("game_date").tip_time_utc.min()
    for day, tip in first_tip.items():                # earlier game days: last report before the first tip
        d = dt.date.fromisoformat(day)
        if d >= d0:
            break
        t = (tip.tz_convert(ET) - pd.Timedelta(minutes=15)).floor("15min")
        while t.date() == d and t.hour >= 6:
            if slot(d, t.hour, t.minute) == "200":
                break
            t -= pd.Timedelta(minutes=15)
    for h in range(24):                               # the day itself: every 15-minute report
        for m in (0, 15, 30, 45):
            slot(d0, h, m)
    return done


def _parse_reports(done: dict) -> pd.DataFrame:
    from .pipeline.parse_reports import parse_pdf
    frames = []
    for fn, r in done.items():
        if r["http_status"] != "200":
            continue
        cache = LIVE / "parsed" / (fn + ".parquet")
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            _, rows = parse_pdf(LIVE / "reports" / fn)
            df = pd.DataFrame(rows, columns=["page", "row_top", "game_date", "game_time", "matchup", "team",
                                             "player_name_raw", "status", "reason_raw", "team_not_yet_submitted",
                                             "group_label_on_row"])
            df.to_parquet(cache, index=False)
        df["report_id"] = fn
        df["published_utc"] = r["last_modified_utc"] or None
        df["slot_et"] = r["slot_et"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _match(li: pd.DataFrame, games: pd.DataFrame, cands: list[pd.DataFrame]) -> pd.DataFrame:
    li["game_date_iso"] = pd.to_datetime(li.game_date, format="%m/%d/%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    mu = li.matchup.fillna("").str.replace(" ", "").str.upper().str.split("@", expand=True)
    li["away"], li["home"] = mu[0], mu[1]
    li = li.drop(columns="game_date").merge(
        games[["game_id", "game_date", "home", "away", "tip_time_utc"]].rename(columns={"game_date": "game_date_iso"}),
        on=["game_date_iso", "home", "away"], how="inner")
    li["team_code"] = li.team.map(lambda t: TEAM_NAMES.get(_k(t)))
    li["reason_category"] = li.reason_raw.map(classify_reason)
    pub = pd.to_datetime(li.published_utc, utc=True, errors="coerce")
    sl = pd.to_datetime(li.slot_et, utc=True)
    li["published_utc"] = pub.where(((pub - sl).dt.total_seconds() / 60).between(-5, 180), sl)
    maps = []
    for c in cands:                                   # most specific first: team-season, league, earlier season
        c = c.copy()
        c["key"] = c.name.map(lambda n: name_key(n, last_first=False))
        maps.append((c.groupby(["team", "key"]).pid.agg(lambda x: sorted(set(int(v) for v in x))),
                     c.groupby("key").pid.agg(lambda x: sorted(set(int(v) for v in x)))))

    def one(team, raw):
        if not isinstance(raw, str):
            return None
        for k in dict.fromkeys([name_key(raw), name_key_compact(raw)]):
            for tmap, lmap in maps:
                for v in (tmap.get((team, k)), lmap.get(k)):
                    if v is not None and len(v) == 1:
                        return v[0]
        return None

    keys = li[["team_code", "player_name_raw"]].drop_duplicates()
    keys["person_id"] = [one(t, n) for t, n in zip(keys.team_code, keys.player_name_raw)]
    return li.merge(keys, on=["team_code", "player_name_raw"], how="left")


# ------------------------------------------------------------------ features + board
def _prior_games(tl: pd.DataFrame, season: str) -> pd.DataFrame:
    t = tl[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP"]].copy()
    t["is_home"] = t.MATCHUP.str.contains("vs.", regex=False)
    h = t[t.is_home].rename(columns={"TEAM_ABBREVIATION": "home"})[["GAME_ID", "GAME_DATE", "home"]]
    a = t[~t.is_home].rename(columns={"TEAM_ABBREVIATION": "away"})[["GAME_ID", "away"]]
    g = h.merge(a, on="GAME_ID").rename(columns={"GAME_ID": "game_id", "GAME_DATE": "game_date"})
    g["tip_time_utc"] = pd.to_datetime(g.game_date + " 23:00", utc=True)
    g["season"] = season
    return g


def _box(pl: pd.DataFrame) -> pd.DataFrame:
    b = pl[["GAME_ID", "PLAYER_ID", "MIN"]].rename(columns={"GAME_ID": "game_id", "PLAYER_ID": "person_id"})
    b["seconds"] = pd.to_numeric(b.MIN, errors="coerce").fillna(0) * 60
    b["played"] = b.seconds > 0
    return b[["game_id", "person_id", "seconds", "played"]]


def _display_name(raw: str) -> str:
    """'Porter Jr., Kevin' -> 'Kevin Porter Jr.'"""
    last, _, first = str(raw).partition(",")
    return f"{first.strip()} {last.strip()}".strip()


def _reason_text(raw) -> str:
    """'Injury/Illness - Left Ankle; Sprain' -> 'Left Ankle Sprain'"""
    s = "" if raw is None or (isinstance(raw, float) and np.isnan(raw)) else str(raw)
    return " ".join(s.split(" - ", 1)[-1].replace(";", " ").split())


def build_board(date: str, fetch: bool = True, refresh_stats: bool = True) -> dict:
    season = season_of(date)
    prev = prior_season(season)
    games = _schedule(season, refresh=refresh_stats or not (LIVE / "nba" / f"schedule_{season}.json").exists())
    day_games = games[games.game_date == date].sort_values(["tip_time_utc", "game_id"])
    names = available()
    board = {"date": date, "default_model": current(), "latest_report_et": None, "games": [],
             "models": [{"name": n, "label": ARCHS[n][0],
                         **{k: load_meta(n).get("accuracy", {}).get("all", {}).get(k) for k in ("log_loss", "auc")}}
                        for n in names]}
    pl, tl = _gamelogs(season, refresh=refresh_stats)
    pl0, tl0 = _gamelogs(prev, refresh=False)
    cap, cap0 = _players(season, refresh=refresh_stats), _players(prev, refresh=False)
    if fetch:
        done = _fetch_reports(games, date)
    else:
        with (LIVE / "reports_log.csv").open(newline="", encoding="utf-8") as f:
            done = {r["filename"]: r for r in csv.DictReader(f)}
    raw = _parse_reports(done)
    players = pd.DataFrame()
    if not raw.empty:
        cands = [pl[["TEAM_ABBREVIATION", "PLAYER_ID", "PLAYER_NAME"]].set_axis(["team", "pid", "name"], axis=1),
                 cap[["TEAM_ABBREVIATION", "PERSON_ID", "DISPLAY_FIRST_LAST"]].set_axis(["team", "pid", "name"], axis=1),
                 cap0[["TEAM_ABBREVIATION", "PERSON_ID", "DISPLAY_FIRST_LAST"]].set_axis(["team", "pid", "name"], axis=1)]
        li = _match(raw, games, cands)
        li = li[li.player_name_raw.notna()]
        tip = pd.to_datetime(li.tip_time_utc, utc=True)
        li = pd.DataFrame({
            "report_id": li.report_id, "report_published_et": li.published_utc, "game_id": li.game_id,
            "season": season, "game_date": li.game_date_iso, "team_code": li.team_code,
            "player_name_raw": li.player_name_raw, "person_id": li.person_id, "status": li.status,
            "reason_raw": li.reason_raw, "reason_category": li.reason_category,
            "team_not_yet_submitted": li.team_not_yet_submitted.fillna(False).astype(bool),
            "minutes_to_tip": (tip - li.published_utc).dt.total_seconds() / 60})
        li = li[li.report_published_et <= pd.Timestamp.now(tz="UTC")]
        allgames = pd.concat([games[["game_id", "season", "game_date", "home", "away", "tip_time_utc"]],
                              _prior_games(tl0, prev)], ignore_index=True)
        rows = features(li, allgames, pd.concat([_box(pl), _box(pl0)], ignore_index=True))
        players = _score_day(rows, date, pl)
        if not players.empty:
            board["latest_report_et"] = players.attrs["latest_report"].tz_convert(ET).isoformat(timespec="seconds")

    for g in day_games.itertuples():
        p = players[players.game_id == g.game_id] if not players.empty else players
        state = {1: "scheduled", 2: "live", 3: "final"}.get(int(g.game_status), "scheduled")
        game = {"game_id": g.game_id, "tip_utc": g.tip_time_utc.isoformat(), "tip_et": _et_clock(g.tip_time_utc),
                "state": state, "status_text": g.status_text, "teams": []}
        for side in ("away", "home"):
            code = getattr(g, side)
            tp = p[p.team_code == code].copy() if not p.empty else p
            if state == "final" and not tp.empty:      # the game log lists only players who got minutes
                tp["result"] = tp.result.fillna("dnp")
            game["teams"].append({
                "side": side, "code": code, "team_id": int(getattr(g, f"{side}_id")),
                "name": getattr(g, f"{side}_name"),
                "score": None if state == "scheduled" else getattr(g, f"{side}_score"),
                "players": [] if tp.empty else [{k: None if isinstance(v, float) and np.isnan(v) else v for k, v in r.items()}
                                                for r in tp.drop(columns=["game_id", "team_code"]).to_dict("records")]})
                # (pandas stores a missing string as NaN, which is not valid JSON, so blanks become null)
        board["games"].append(game)
    return board


def _score_day(rows: pd.DataFrame, date: str, pl: pd.DataFrame) -> pd.DataFrame:
    """One row per player on the board for a game on `date` (see the module docstring), with the model's chance."""
    if HISTORY.exists():                               # career Questionable record before this season
        h = pd.read_csv(HISTORY)
        rows = rows.merge(h, on="person_id", how="left")
        rows["q_listed_before"] += rows.q_listed.fillna(0).astype(int)
        rows["q_played_before"] += rows.q_played.fillna(0).astype(int)
    day = rows[(rows.game_date == date) & (rows.reason_category != "g_league")].copy()
    if day.empty:
        return pd.DataFrame()
    day["rt"] = pd.to_datetime(day.report_time_utc, utc=True)
    day = day.sort_values("rt")
    team_last = day.groupby(["game_id", "team_code"]).rt.max().rename("team_last")
    path = day.groupby(["game_id", "person_id"]).status.agg(lambda s: list(s[s.ne(s.shift())]))
    last = day.groupby(["game_id", "person_id"]).tail(1).set_index(["game_id", "person_id"])
    last["path"] = path
    last = last.reset_index().merge(team_last.reset_index(), on=["game_id", "team_code"])
    cleared = last.rt < last.team_last                 # dropped from his team's latest report
    last.loc[cleared, "status"] = "Cleared"
    last["path"] = [p + ["Cleared"] if c else p for p, c in zip(last.path, cleared)]
    # on the board: currently Probable / Questionable / Doubtful, or moved today from one of those to Available /
    # off the report (upgraded) or to Out (downgraded). Players listed only Available or Out are left off.
    was_listed = np.array([any(s in MODEL_STATUSES for s in p) for p in last.path], dtype=bool)
    last = last[last.status.isin(MODEL_STATUSES) | (last.status.isin(["Available", "Cleared", "Out"]) & was_listed)]
    if last.empty:
        return pd.DataFrame()
    last = last.reset_index(drop=True)
    scored = last.status.isin(MODEL_STATUSES)
    # every fitted model scores every player, so the page can switch between them; p_play / why are the default's
    per_model = {}
    for name in available():
        p, why = pd.Series(np.nan, index=last.index), pd.Series(None, index=last.index, dtype=object)
        if scored.any():
            model = load(name)
            p[scored] = predict(model, last[scored])
            why[scored] = explain(model, last[scored], load_meta(name)["reference"], name=name)
        per_model[name] = (p, why)
    last["p_play"], last["why"] = per_model.get(current(), (pd.Series(np.nan, index=last.index), None))
    last["models"] = [{n: {"p_play": None if not s or pd.isna(p[i]) else round(float(p[i]), 4),
                           "why": why[i] if s and isinstance(why[i], str) else None}
                       for n, (p, why) in per_model.items()} for i, s in zip(last.index, scored)]
    box = _box(pl)
    mins = dict(zip(zip(box.game_id, box.person_id.astype(int)), box.seconds / 60))
    last["minutes"] = [mins.get((g, int(p))) for g, p in zip(last.game_id, last.person_id)]
    last["result"] = [None if m is None else ("played" if m > 0 else "dnp") for m in last.minutes]
    out = pd.DataFrame({
        "game_id": last.game_id, "team_code": last.team_code, "person_id": last.person_id.astype(int),
        "name": last.player_name.map(_display_name), "status": last.status, "path": last.path,
        "upgraded": last.status.isin(["Available", "Cleared"]), "downgraded": last.status.eq("Out"),
        "reason": last.reason_raw.map(_reason_text),
        "p_play": last.p_play.round(4).astype(object).where(scored, None), "why": last.why, "models": last.models,
        "result": last.result, "minutes": last.minutes.astype(object).where(last.minutes.notna(), None)})
    order = {"Out": -1, "Questionable": 0, "Doubtful": 1, "Probable": 2}    # ruled out first, upgraded last
    out = out.assign(_o=last.status.map(order).fillna(3), _p=-last.p_play.fillna(-1)).sort_values(
        ["game_id", "team_code", "_o", "_p", "name"]).drop(columns=["_o", "_p"])
    out.attrs["latest_report"] = day.rt.max()
    return out


def read_board(date: str) -> dict:
    """The last board written for `date` (empty until the first update finishes)."""
    p = LIVE / f"board_{date}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"date": date, "games": []}


def wait_for_report(slot: dt.datetime, until: dt.datetime) -> bool:
    """Request the injury report for `slot` (an ET quarter hour) once a second until it is published or `until`
    passes. The NBA posts each report a few seconds after its slot time. Returns True once the PDF is saved."""
    fn = quarter_name(slot.date(), slot.hour, slot.minute)
    if (LIVE / "reports" / fn).exists():
        return True
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/pdf"})
    while dt.datetime.now(ET) < until:
        _rl_rep.wait()                                # at most one request per second
        try:
            r = s.get(REPORT_BASE_URL + fn, timeout=30)
            if r.status_code == 200 and r.content.startswith(b"%PDF"):
                return True                           # update() fetches and logs it with the rest of the day
        except requests.RequestException:
            pass
    return False


def update(date: str | None = None, refresh_stats: bool = True) -> dict:
    """Fetch, score and write data/live/board_<date>.json. Thread-safe; returns the status dict.
    refresh_stats=False reuses the cached schedule / game logs (used right after a new report arrives)."""
    date = date or today_et()
    if not _lock.acquire(blocking=False):
        return read_status()
    t0 = time.time()
    try:
        _write_status(running=True, started=dt.datetime.now(ET).isoformat(timespec="seconds"), date=date)
        board = build_board(date, refresh_stats=refresh_stats)
        board["updated_et"] = dt.datetime.now(ET).isoformat(timespec="seconds")
        tmp = LIVE / f"board_{date}.json.tmp"
        tmp.write_text(json.dumps(board, default=str), encoding="utf-8")
        tmp.replace(LIVE / f"board_{date}.json")
        _write_status(running=False, ok=True, seconds=round(time.time() - t0), error="",
                      players=sum(len(t["players"]) for g in board["games"] for t in g["teams"]),
                      latest_report=board["latest_report_et"] or "", finished=board["updated_et"])
    except Exception as e:  # keep the server alive; surface the error
        _write_status(running=False, ok=False, seconds=round(time.time() - t0), error=repr(e)[-2000:],
                      finished=dt.datetime.now(ET).isoformat(timespec="seconds"))
    finally:
        _lock.release()
    return read_status()


if __name__ == "__main__":
    import sys
    print(update(sys.argv[1] if len(sys.argv) > 1 else None))
