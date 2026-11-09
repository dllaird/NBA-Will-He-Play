"""Build the game and player-game tables from the cached stats.nba.com responses.

Outputs (data/build/interim):
  games_base.parquet    one row per regular-season game: teams, team ids, exact tip time
  box_players.parquet   one row per player per game in the box score or on the inactive list, with seconds played
  perf_logs.parquet     player game logs (names, used to match report names to player ids)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import INTERIM, RAW_NBA, SEASONS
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


def _summary(gid: str) -> dict | None:
    p = RAW_NBA / "boxscoresummaryv3" / f"{gid}.json"
    return json.loads(p.read_text(encoding="utf-8"))["boxScoreSummary"] if p.exists() else None


def build_games() -> pd.DataFrame:
    rows = []
    for s in SEASONS:
        tl = league_game_log(s)
        assert set(tl.GAME_ID.str[:3]) == {"002"}, "non-regular-season ids in the regular-season log"
        sch = schedule_league(s)
        sch = sch[sch.gameId.str[:3] == "002"].set_index("gameId")
        for gid, g in tl.groupby("GAME_ID"):
            if len(g) != 2:
                raise ValueError(f"game {gid} has {len(g)} team rows")
            sc = sch.loc[gid] if gid in sch.index else None
            if sc is not None:  # the schedule is authoritative for home / away (neutral sites show '@' twice)
                h = g[g.TEAM_ID.astype(int) == int(sc.home_team_id)]
                a = g[g.TEAM_ID.astype(int) == int(sc.away_team_id)]
            else:
                h, a = g[g.MATCHUP.str.contains(" vs. ")], g[g.MATCHUP.str.contains(" @ ")]
            if len(h) != 1 or len(a) != 1:
                raise ValueError(f"cannot determine home/away for {gid}")
            h, a = h.iloc[0], a.iloc[0]
            bs = _summary(gid)
            rows.append({"game_id": gid, "season": s, "game_date": h.GAME_DATE,
                         "home": h.TEAM_ABBREVIATION, "away": a.TEAM_ABBREVIATION,
                         "tip_time_utc": (bs or {}).get("gameTimeUTC") or (None if sc is None else sc.gameDateTimeUTC)})
    games = pd.DataFrame(rows)
    games["tip_time_utc"] = pd.to_datetime(games.tip_time_utc, utc=True)
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def build_box_players(game_ids) -> tuple[pd.DataFrame, list[str]]:
    rows, missing = [], []
    for gid in game_ids:
        pt = RAW_NBA / "boxscoretraditionalv3" / f"{gid}.json"
        if not pt.exists():
            missing.append(gid)
            continue
        bt = json.loads(pt.read_text(encoding="utf-8"))["boxScoreTraditional"]
        bs = _summary(gid)
        for side in ("homeTeam", "awayTeam"):
            t = bt[side]
            for p in t["players"]:
                rows.append({"game_id": gid, "team": t["teamTricode"], "person_id": int(p["personId"]),
                             "first_name": p["firstName"], "family_name": p["familyName"],
                             "seconds": mmss_to_seconds(p["statistics"].get("minutes"))})
            # inactive players are not in the box score, but their names help match report rows to player ids
            for p in ((bs or {}).get(side) or {}).get("inactives") or []:
                rows.append({"game_id": gid, "team": bs[side]["teamTricode"], "person_id": int(p["personId"]),
                             "first_name": p.get("firstName"), "family_name": p.get("familyName"), "seconds": 0})
    df = pd.DataFrame(rows).drop_duplicates(["game_id", "person_id"], keep="first")   # box row wins over inactive
    df["played"] = df.seconds > 0
    log.info("box players rows=%d games=%d missing_games=%d", len(df), df.game_id.nunique(), len(missing))
    return df.reset_index(drop=True), missing


def run() -> None:
    games = build_games()
    games.to_parquet(INTERIM / "games_base.parquet", index=False)
    box, missing = build_box_players(games.game_id)
    box = box.merge(games[["game_id", "season"]], on="game_id", how="left")
    box.to_parquet(INTERIM / "box_players.parquet", index=False)
    if missing:
        log.warning("%d games have no box score: %s", len(missing), missing[:10])
    perf = pd.concat([player_game_logs(s) for s in SEASONS], ignore_index=True)
    perf = perf[perf.GAME_ID.str[:3] == "002"][["SEASON_YEAR", "TEAM_ABBREVIATION", "PLAYER_ID", "PLAYER_NAME"]]
    perf.drop_duplicates().to_parquet(INTERIM / "perf_logs.parquet", index=False)
    log.info("games=%d box=%d", len(games), len(box))
