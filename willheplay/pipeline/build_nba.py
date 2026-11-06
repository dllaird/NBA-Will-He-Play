"""Build game-level and player-game outcome tables from cached stats.nba.com JSON.

Outputs (data/interim):
  games_base.parquet      one row per regular-season game
  box_players.parquet     one row per player per game in the box score or inactive list
  perf_logs.parquet       PlayerGameLogs (Base/Advanced/Misc/Scoring/Usage) merged
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import INTERIM, RAW_NBA, ROOT, SEASONS
from .nba_data import league_game_log, player_game_logs, schedule_league
from .util import get_logger

log = get_logger("willheplay.build_nba")


def mmss_to_seconds(s) -> int:
    if s is None or (isinstance(s, float) and np.isnan(s)) or s == "":
        return 0
    s = str(s)
    if ":" in s:
        m, sec = s.split(":")[:2]
        return int(float(m)) * 60 + int(float(sec))
    return int(round(float(s) * 60))


def build_games() -> pd.DataFrame:
    rows = []
    for s in SEASONS:
        tl = league_game_log(s)
        assert set(tl.GAME_ID.str[:3]) == {"002"}, "schema drift: non-regular-season ids in RS log"
        sch = schedule_league(s)
        sch = sch[sch.gameId.str[:3] == "002"].set_index("gameId")
        for gid, g in tl.groupby("GAME_ID"):
            if len(g) != 2:
                raise ValueError(f"game {gid} has {len(g)} team rows")
            sc = sch.loc[gid] if gid in sch.index else None
            if sc is not None:  # schedule is authoritative for home/away (neutral sites show '@' twice)
                h = g[g.TEAM_ID.astype(int) == int(sc.home_team_id)]
                a = g[g.TEAM_ID.astype(int) == int(sc.away_team_id)]
            else:
                h = g[g.MATCHUP.str.contains(" vs. ")]
                a = g[g.MATCHUP.str.contains(" @ ")]
            if len(h) != 1 or len(a) != 1:
                raise ValueError(f"cannot determine home/away for {gid}")
            h, a = h.iloc[0], a.iloc[0]
            rows.append({
                "game_id": gid, "season": s, "game_date": h.GAME_DATE,
                "home": h.TEAM_ABBREVIATION, "away": a.TEAM_ABBREVIATION,
                "home_team_id": int(h.TEAM_ID), "away_team_id": int(a.TEAM_ID),
                "home_score": int(h.PTS), "away_score": int(a.PTS),
                "margin": int(h.PTS) - int(a.PTS), "total_points": int(h.PTS) + int(a.PTS),
                "overtime": int(h.MIN) > 240,
                "n_ot": max(0, round((int(h.MIN) - 240) / 25)),
                "nba_cup_game": bool(sc is not None and str(sc.gameSubtype).startswith("in-season")),
                "nba_cup_knockout": bool(sc is not None and sc.gameSubtype == "in-season-knockout"),
                "global_game": bool(sc is not None and sc.gameSubtype == "Global Games"),
                "arena_name": None if sc is None else sc.arenaName,
                "arena_city": None if sc is None else sc.arenaCity,
                "is_neutral": None if sc is None else bool(sc.isNeutral),
                "sched_tip_utc_schedule": None if sc is None else sc.gameDateTimeUTC,
                "national_tv_schedule": None if sc is None else sc.national_tv_schedule,
            })
    games = pd.DataFrame(rows)
    # tip time + national TV from BoxScoreSummaryV3
    tips, tv, att = [], [], []
    for gid in games.game_id:
        p = RAW_NBA / "boxscoresummaryv3" / f"{gid}.json"
        if p.exists():
            bs = json.loads(p.read_text(encoding="utf-8"))["boxScoreSummary"]
            tips.append(bs.get("gameTimeUTC"))
            nb = (bs.get("broadcasters") or {}).get("nationalBroadcasters") or []
            tv.append(";".join(sorted({b.get("broadcasterDisplay", "") for b in nb})) or None)
            att.append(bs.get("attendance"))
        else:
            tips.append(None)
            tv.append(None)
            att.append(None)
    games["tip_time_utc"] = pd.to_datetime(pd.Series(tips, index=games.index), utc=True)
    fallback = pd.to_datetime(games.sched_tip_utc_schedule, utc=True)
    games["tip_source"] = np.where(games.tip_time_utc.notna(), "boxscoresummaryv3", "schedule")
    games["tip_time_utc"] = games.tip_time_utc.fillna(fallback)
    # national TV: schedule (one consistent source for every game); summary as fallback
    games["national_tv"] = games.national_tv_schedule.where(games.national_tv_schedule.notna(),
                                                             pd.Series(tv, index=games.index))
    games["national_tv_flag"] = games.national_tv.notna()
    games = games.drop(columns=["national_tv_schedule"])
    games["tip_time_et"] = games.tip_time_utc.dt.tz_convert("America/New_York")
    games = games.drop(columns=["sched_tip_utc_schedule"]).sort_values(["game_date", "game_id"])
    return games.reset_index(drop=True)


def build_box_players(game_ids) -> pd.DataFrame:
    rows = []
    missing, no_summary = [], []
    for gid in game_ids:
        pt = RAW_NBA / "boxscoretraditionalv3" / f"{gid}.json"
        ps = RAW_NBA / "boxscoresummaryv3" / f"{gid}.json"
        if not pt.exists():
            missing.append(gid)
            continue
        bt = json.loads(pt.read_text(encoding="utf-8"))["boxScoreTraditional"]
        bs = json.loads(ps.read_text(encoding="utf-8"))["boxScoreSummary"] if ps.exists() else None
        if bs is None:
            no_summary.append(gid)
        for side in ("homeTeam", "awayTeam"):
            t = bt[side]
            for p in t["players"]:
                st = p["statistics"]
                rows.append({"game_id": gid, "team_id": t["teamId"], "team": t["teamTricode"],
                             "person_id": int(p["personId"]),
                             "first_name": p["firstName"], "family_name": p["familyName"],
                             "in_box": True, "inactive": False,
                             "started": bool(str(p.get("position") or "").strip()),
                             "comment": (p.get("comment") or "").strip(),
                             "seconds": mmss_to_seconds(st.get("minutes")),
                             "plus_minus": st.get("plusMinusPoints")})
            for p in ((bs or {}).get(side) or {}).get("inactives") or []:
                rows.append({"game_id": gid, "team_id": bs[side]["teamId"], "team": bs[side]["teamTricode"],
                             "person_id": int(p["personId"]), "first_name": p.get("firstName"),
                             "family_name": p.get("familyName"), "in_box": False, "inactive": True,
                             "started": False, "comment": "INACTIVE", "seconds": 0, "plus_minus": None})
    df = pd.DataFrame(rows)
    # a player both in the box (with a DND comment) and on the inactive list: keep box row, flag inactive
    dup = df.duplicated(["game_id", "person_id"], keep=False)
    if dup.any():
        inact = df[dup & df.inactive][["game_id", "person_id"]].assign(_inact=True)
        df = df[~(dup & df.inactive)].merge(inact, on=["game_id", "person_id"], how="left")
        df["inactive"] = df.inactive | df._inact.fillna(False).astype(bool)
        df = df.drop(columns="_inact")
    c = df.comment.str.upper()
    df["dnp_cd"] = c.str.startswith("DNP") & c.str.contains("COACH")
    df["dnd"] = c.str.startswith("DND")
    df["nwt"] = c.str.startswith("NWT")
    df["active"] = df.in_box & ~df.inactive & ~df.dnd & ~df.nwt
    df["played"] = df.seconds > 0
    df["inactive_list_available"] = ~df.game_id.isin(set(no_summary))
    log.info("box players rows=%d games=%d missing_games=%d games_without_summary=%d", len(df), df.game_id.nunique(),
             len(missing), len(no_summary))
    return df, missing


def build_perf_logs() -> pd.DataFrame:
    keys = ["PLAYER_ID", "GAME_ID"]
    out = None
    for m in ["Base", "Advanced", "Misc", "Scoring", "Usage"]:
        frames = []
        for s in SEASONS:
            d = player_game_logs(s, m)
            frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        d = d[[c for c in d.columns if not c.endswith("_RANK")]]
        if out is None:
            out = d
        else:
            new = [c for c in d.columns if c not in out.columns or c in keys]
            out = out.merge(d[new], on=keys, how="left")
    out = out[out.GAME_ID.str[:3] == "002"]
    return out


def run() -> None:
    games = build_games()
    games.to_parquet(INTERIM / "games_base.parquet", index=False)
    box, missing = build_box_players(games.game_id)
    box = box.merge(games[["game_id", "season", "game_date"]], on="game_id", how="left")
    box.to_parquet(INTERIM / "box_players.parquet", index=False)
    pd.Series(missing, name="game_id").to_csv(INTERIM / "box_missing_games.csv", index=False)
    perf = build_perf_logs()
    perf.to_parquet(INTERIM / "perf_logs.parquet", index=False)
    log.info("games=%d box=%d perf=%d", len(games), len(box), len(perf))


if __name__ == "__main__":
    run()
