"""Live scoring: fetch today's injury reports and score every listed player with the compact model.

update(date) does, for the season containing `date`:
  1. schedule, game logs and player list from stats.nba.com (this season + last season, cached)
  2. injury-report PDFs: the last report of each earlier game day (for listing streaks and records)
     and every 15-minute report of `date`
  3. parse + match rows to games, teams and players
  4. build the same features as the dataset (willheplay.dataset.build), adding each player's career
     Questionable / Probable record from models/player_history.csv
  5. write data/live/board_<date>.csv: one row per player listed for a game that day, with the chance he plays

Chance to play: Out -> 0; Available or dropped from the report -> 100; Questionable / Probable / Doubtful
-> the model (non-health reasons: the historical play rate for that status); after the game -> 100 if he
played, 0 if not.  Everything is cached under data/live/ (gitignored), created on first update.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import threading
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .dataset import build
from .model import WEIGHTS, load_weights, predict
from .pipeline.config import DATA, REPORT_BASE_URL, USER_AGENT
from .pipeline.download_reports import quarter_name
from .pipeline.listings import TEAM_NAMES, _k, classify_reason, name_key, name_key_compact
from .pipeline.util import RateLimiter, atomic_write_bytes

ET = ZoneInfo("America/New_York")
LIVE = DATA / "live"
STATUS_FILE = LIVE / "update_status.json"
HISTORY = WEIGHTS.parent / "player_history.csv"
HEALTH = ["injury", "illness", "injury_management", "rest"]
ABBR = {"Out": "Out", "Doubtful": "D", "Questionable": "Q", "Probable": "P", "Available": "Avail", "Cleared": "Cleared"}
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


def _schedule(season: str, refresh: bool = True) -> pd.DataFrame:
    from nba_api.stats.endpoints import scheduleleaguev2
    sd = _nba(lambda: scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=90), f"schedule_{season}", refresh=refresh)
    rows = [{"game_id": g["gameId"], "tip_time_utc": g["gameDateTimeUTC"], "home": g["homeTeam"]["teamTricode"],
             "away": g["awayTeam"]["teamTricode"], "game_status": g["gameStatus"]}
            for gd in sd["leagueSchedule"]["gameDates"] for g in gd["games"] if g["gameId"].startswith("002")]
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
    cls = li.reason_raw.map(classify_reason)
    li["reason_category"] = [c[0] for c in cls]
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


def build_board(date: str, fetch: bool = True, refresh_stats: bool = True) -> pd.DataFrame:
    season = season_of(date)
    prev = prior_season(season)
    games = _schedule(season, refresh=refresh_stats or not (LIVE / "nba" / f"schedule_{season}.json").exists())
    pl, tl = _gamelogs(season, refresh=refresh_stats)
    pl0, tl0 = _gamelogs(prev, refresh=False)
    cap, cap0 = _players(season, refresh=refresh_stats), _players(prev, refresh=False)
    done = _fetch_reports(games, date) if fetch else {}
    if not fetch:
        log = LIVE / "reports_log.csv"
        with log.open(newline="", encoding="utf-8") as f:
            done = {r["filename"]: r for r in csv.DictReader(f)}
    raw = _parse_reports(done)
    if raw.empty:
        return pd.DataFrame()
    cands = [pl[["TEAM_ABBREVIATION", "PLAYER_ID", "PLAYER_NAME"]].set_axis(["team", "pid", "name"], axis=1),
             cap[["TEAM_ABBREVIATION", "PERSON_ID", "DISPLAY_FIRST_LAST"]].set_axis(["team", "pid", "name"], axis=1),
             cap0[["TEAM_ABBREVIATION", "PERSON_ID", "DISPLAY_FIRST_LAST"]].set_axis(["team", "pid", "name"], axis=1)]
    li = _match(raw, games, cands)
    li = li[li.player_name_raw.notna()]
    tip = pd.to_datetime(li.tip_time_utc, utc=True)
    li = pd.DataFrame({
        "report_id": li.report_id, "report_published_et": li.published_utc, "hourly_equivalent": True,
        "game_id": li.game_id, "season": season, "game_date": li.game_date_iso, "team_code": li.team_code,
        "player_name_raw": li.player_name_raw, "person_id": li.person_id, "status": li.status,
        "reason_raw": li.reason_raw, "reason_category": li.reason_category,
        "team_not_yet_submitted": li.team_not_yet_submitted.fillna(False).astype(bool),
        "minutes_to_tip": (tip - li.published_utc).dt.total_seconds() / 60})
    li = li[li.report_published_et <= pd.Timestamp.now(tz="UTC")]
    allgames = pd.concat([games[["game_id", "season", "game_date", "home", "away", "tip_time_utc"]],
                          _prior_games(tl0, prev)], ignore_index=True)
    rows = build(li, allgames, pd.concat([_box(pl), _box(pl0)], ignore_index=True))

    # career record offsets (everything before this season)
    if HISTORY.exists():
        h = pd.read_csv(HISTORY)
        rows = rows.merge(h, on="person_id", how="left")
        for a, b in [("q_listed_before", "q_listed"), ("q_played_before", "q_played"),
                     ("p_listed_before", "p_listed"), ("p_played_before", "p_played")]:
            rows[a] = rows[a] + rows[b].fillna(0).astype(int)
        rows["q_record"] = np.log(((rows.q_played_before + 2.2) / (rows.q_listed_before + 4)) /
                                  (1 - (rows.q_played_before + 2.2) / (rows.q_listed_before + 4)))
        rows["p_record"] = np.log(((rows.p_played_before + 3.6) / (rows.p_listed_before + 4)) /
                                  (1 - (rows.p_played_before + 3.6) / (rows.p_listed_before + 4)))

    # ---- the day's board: each player's latest row for each game on `date`
    day = rows[(rows.game_date == date) & (rows.reason_category != "g_league")].copy()
    if day.empty:
        return pd.DataFrame()
    day["rt"] = pd.to_datetime(day.report_time_utc, utc=True)
    day = day.sort_values("rt")
    latest_report = day.rt.max()
    # only players whose FIRST listing for the game was Probable, Questionable or Doubtful (they stay on the
    # board whatever their status becomes later)
    first = day.groupby(["game_id", "person_id"]).status.first()
    keep = first[first.isin(["Probable", "Questionable", "Doubtful"])].index
    day = day[pd.MultiIndex.from_frame(day[["game_id", "person_id"]]).isin(keep)]
    if day.empty:
        return pd.DataFrame()
    team_last = day.groupby(["game_id", "team_code"]).rt.max().rename("team_last")
    path = day.groupby(["game_id", "person_id"]).status.agg(
        lambda s: " → ".join(ABBR.get(x, x) for x in s[s.ne(s.shift())]))
    last = day.groupby(["game_id", "person_id"]).tail(1).set_index(["game_id", "person_id"])
    last["statuses"] = path
    last = last.reset_index().merge(team_last.reset_index(), on=["game_id", "team_code"])
    cleared = last.rt < last.team_last
    last.loc[cleared, "status"] = "Cleared"
    last.loc[cleared, "statuses"] = last.loc[cleared, "statuses"] + " → Cleared"

    w = load_weights()
    m = last.in_model.eq(1) & ~cleared
    last["p_model"] = np.nan
    if m.any():
        last.loc[m, "p_model"] = predict(last[m], w)
    played = set(zip(_box(pl).query("played").game_id, _box(pl).query("played").person_id.astype(int)))
    last = last.drop(columns=["home", "tip_time_utc"]).merge(
        games[["game_id", "home", "away", "tip_time_utc", "game_status"]], on="game_id")
    fb = w.get("fallback_play_rate_non_health", {})

    def chance(r):
        if (r.game_id, int(r.person_id)) in played:
            return 100.0, "Played"
        if r.game_status == 3:
            return 0.0, "Did not play"
        if r.status == "Out":
            return 0.0, "Ruled out"
        if r.status in ("Available", "Cleared"):
            return 100.0, "Active / cleared"
        if pd.notna(r.p_model):
            return 100 * r.p_model, "Model"
        if r.status in fb:
            return 100 * fb[r.status], "Historical rate (non-injury reason)"
        return np.nan, "—"

    last[["chance", "basis"]] = last.apply(lambda r: pd.Series(chance(r)), axis=1)
    last["tip"] = pd.to_datetime(last.tip_time_utc, utc=True)
    last["tip_et"] = last.tip.dt.tz_convert(ET).dt.strftime("%I:%M %p").str.lstrip("0")
    last["game_state"] = last.game_status.map({1: "Scheduled", 2: "In progress", 3: "Final"}).fillna("Scheduled")
    last["side"] = np.where(last.team_code == last.home, "home", "away")
    last["as_of"] = last.team_last.dt.tz_convert(ET).dt.strftime("%I:%M %p").str.lstrip("0")
    # reason without its category prefix: "Injury/Illness - Left Ankle; Sprain" -> "Left Ankle; Sprain"
    last["reason"] = last.reason_raw.fillna("").str.split(" - ", n=1).str[-1].str.strip()
    cols = ["game_id", "tip", "tip_et", "game_state", "home", "away", "side", "team_code", "person_id", "player_name",
            "status", "statuses", "reason", "reason_category", "chance", "basis", "as_of"]
    out = last[cols].sort_values(["tip", "game_id", "side", "chance"], ascending=[True, True, True, False])
    out.attrs["latest_report"] = latest_report
    return out


def day_games(date: str) -> pd.DataFrame:
    """Every game on `date` (from the cached schedule), so games with no listings still show."""
    p = LIVE / "nba" / f"schedule_{season_of(date)}.json"
    if not p.exists():
        return pd.DataFrame()
    sd = json.loads(p.read_text(encoding="utf-8"))
    rows = [{"game_id": g["gameId"], "tip": g["gameDateTimeUTC"], "home": g["homeTeam"]["teamTricode"],
             "away": g["awayTeam"]["teamTricode"], "game_status": g["gameStatus"]}
            for gd in sd["leagueSchedule"]["gameDates"] for g in gd["games"] if g["gameId"].startswith("002")]
    g = pd.DataFrame(rows)
    g["tip"] = pd.to_datetime(g.tip, utc=True)
    g = g[g.tip.dt.tz_convert(ET).dt.strftime("%Y-%m-%d") == date].sort_values(["tip", "game_id"])
    g["tip_et"] = g.tip.dt.tz_convert(ET).dt.strftime("%I:%M %p").str.lstrip("0")
    g["game_state"] = g.game_status.map({1: "Scheduled", 2: "In progress", 3: "Final"}).fillna("Scheduled")
    return g


def new_reports(date: str | None = None) -> int:
    """Poll the report slots of `date` that are not fetched yet; return how many new PDFs arrived.
    Cheap: earlier slots are cached, so this makes a few requests at most."""
    date = date or today_et()
    p = LIVE / "nba" / f"schedule_{season_of(date)}.json"
    if not p.exists():
        return 1                                      # nothing cached yet: force a full update
    log = LIVE / "reports_log.csv"
    count = lambda: sum(1 for r in csv.DictReader(log.open(newline="", encoding="utf-8"))
                        if r["http_status"] == "200") if log.exists() else 0
    before = count()
    _fetch_reports(_schedule(season_of(date), refresh=False), date)
    return count() - before


def update(date: str | None = None, refresh_stats: bool = True) -> dict:
    """Fetch + score + write data/live/board_<date>.csv. Thread-safe; returns the status dict.
    refresh_stats=False reuses the cached schedule / game logs (used right after a new report arrives)."""
    date = date or today_et()
    if not _lock.acquire(blocking=False):
        return read_status()
    t0 = time.time()
    try:
        _write_status(running=True, started=dt.datetime.now(ET).isoformat(timespec="seconds"), date=date)
        board = build_board(date, refresh_stats=refresh_stats)
        board.to_csv(LIVE / f"board_{date}.csv", index=False)
        lr = board.attrs.get("latest_report")
        _write_status(running=False, ok=True, rows=len(board), seconds=round(time.time() - t0), error="",
                      latest_report=lr.tz_convert(ET).isoformat(timespec="seconds") if lr is not None else "",
                      finished=dt.datetime.now(ET).isoformat(timespec="seconds"))
    except Exception as e:  # keep the app alive; surface the error
        _write_status(running=False, ok=False, seconds=round(time.time() - t0), error=repr(e)[-2000:],
                      finished=dt.datetime.now(ET).isoformat(timespec="seconds"))
    finally:
        _lock.release()
    return read_status()


if __name__ == "__main__":
    import sys
    print(update(sys.argv[1] if len(sys.argv) > 1 else None))
