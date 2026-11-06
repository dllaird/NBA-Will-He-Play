"""stats.nba.com pulls via nba_api, with raw-JSON caching, <=1 req/s and retries.

Every raw response is cached under data/raw/nba_api/<endpoint>/<key>.json and never
re-requested once cached (resumable, idempotent).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .config import RAW_NBA, SEASONS
from .util import RateLimiter, get_logger

log = get_logger("willheplay.nba_data")
_rl = RateLimiter(1.6)  # gentler than 1 req/s: stats.nba.com throttled at ~1 req/s bursts


def _cache_path(endpoint: str, key: str) -> Path:
    d = RAW_NBA / endpoint
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def cached_call(endpoint: str, key: str, factory, retries: int = 10) -> dict:
    """Return cached dict, or call factory() (an nba_api endpoint ctor) and cache get_dict()."""
    p = _cache_path(endpoint, key)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    err = None
    for attempt in range(retries):
        _rl.wait()
        try:
            d = factory().get_dict()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(d), encoding="utf-8")
            tmp.replace(p)
            return d
        except Exception as e:  # network errors / JSON decode errors
            err = e
            back = min(900, 30 * 2 ** attempt)  # throttling: back off up to 15 min
            log.warning("%s %s attempt %d failed: %s; sleeping %ds", endpoint, key, attempt + 1, e, back)
            time.sleep(back)
    raise RuntimeError(f"{endpoint} {key} failed after {retries} attempts: {err}")


def resultset_df(d: dict, idx: int = 0) -> pd.DataFrame:
    rs = d.get("resultSets") or d.get("resultSet")
    if isinstance(rs, dict):
        rs = [rs]
    r = rs[idx]
    return pd.DataFrame(r["rowSet"], columns=r["headers"])


# ---------------------------------------------------------------- season level
def league_game_log(season: str, season_type: str = "Regular Season", who: str = "T") -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog

    key = f"{season}_{season_type.replace(' ', '')}_{who}"
    d = cached_call(
        "leaguegamelog", key,
        lambda: leaguegamelog.LeagueGameLog(season=season, season_type_all_star=season_type,
                                            player_or_team_abbreviation=who, timeout=90),
    )
    return resultset_df(d)


def player_game_logs(season: str, measure: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import playergamelogs

    key = f"{season}_{measure}"
    d = cached_call(
        "playergamelogs", key,
        lambda: playergamelogs.PlayerGameLogs(season_nullable=season, season_type_nullable="Regular Season",
                                              measure_type_player_game_logs_nullable=measure, timeout=120),
    )
    return resultset_df(d)


def common_all_players(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import commonallplayers

    d = cached_call("commonallplayers", season,
                    lambda: commonallplayers.CommonAllPlayers(season=season, is_only_current_season=0, timeout=90))
    return resultset_df(d)


def player_index(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import playerindex

    d = cached_call("playerindex", season,
                    lambda: playerindex.PlayerIndex(season=season, historical_nullable=1, timeout=90))
    return resultset_df(d)


def team_roster(team_id: int, season: str) -> dict:
    from nba_api.stats.endpoints import commonteamroster

    return cached_call("commonteamroster", f"{season}_{team_id}",
                       lambda: commonteamroster.CommonTeamRoster(team_id=team_id, season=season, timeout=60))


def schedule_league(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import scheduleleaguev2

    d = cached_call("scheduleleaguev2", season,
                    lambda: scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=90))
    rows = []
    for gd in d["leagueSchedule"]["gameDates"]:
        for g in gd["games"]:
            r = {k: v for k, v in g.items() if not isinstance(v, (dict, list))}
            r["home_tricode"] = g["homeTeam"]["teamTricode"]
            r["away_tricode"] = g["awayTeam"]["teamTricode"]
            r["home_team_id"] = g["homeTeam"]["teamId"]
            r["away_team_id"] = g["awayTeam"]["teamId"]
            nb = (g.get("broadcasters") or {}).get("nationalBroadcasters") or []
            r["national_tv_schedule"] = ";".join(sorted({b.get("broadcasterDisplay", "") for b in nb})) or None
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- game level
def box_traditional_v3(game_id: str) -> dict:
    from nba_api.stats.endpoints import boxscoretraditionalv3

    return cached_call("boxscoretraditionalv3", game_id,
                       lambda: boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60))


def box_summary_v3(game_id: str) -> dict:
    from nba_api.stats.endpoints import boxscoresummaryv3

    return cached_call("boxscoresummaryv3", game_id,
                       lambda: boxscoresummaryv3.BoxScoreSummaryV3(game_id=game_id, timeout=60))


def box_playertrack_v3(game_id: str) -> dict:
    from nba_api.stats.endpoints import boxscoreplayertrackv3

    return cached_call("boxscoreplayertrackv3", game_id,
                       lambda: boxscoreplayertrackv3.BoxScorePlayerTrackV3(game_id=game_id, timeout=60))


def box_hustle_v2(game_id: str) -> dict:
    from nba_api.stats.endpoints import boxscorehustlev2

    return cached_call("boxscorehustlev2", game_id,
                       lambda: boxscorehustlev2.BoxScoreHustleV2(game_id=game_id, timeout=60))


# ---------------------------------------------------------------- stage driver
MEASURES = ["Base", "Advanced", "Misc", "Scoring", "Usage"]


def season_games(season: str) -> pd.DataFrame:
    """All games of a season across season types, with GAME_ID prefix (regular season = '002')."""
    tl = league_game_log(season, "Regular Season", "T")
    return tl


def download_season_level() -> None:
    for s in SEASONS:
        league_game_log(s, "Regular Season", "T")
        league_game_log(s, "Regular Season", "P")
        common_all_players(s)
        schedule_league(s)
        try:
            player_index(s)
        except Exception as e:  # optional
            log.warning("player_index %s failed: %s", s, e)
        for m in MEASURES:
            try:
                player_game_logs(s, m)
            except Exception as e:
                log.warning("player_game_logs %s %s failed: %s", s, m, e)
        log.info("season-level done %s", s)


def all_regular_season_game_ids() -> list[str]:
    ids = []
    for s in SEASONS:
        tl = league_game_log(s, "Regular Season", "T")
        ids += sorted(tl["GAME_ID"].astype(str).unique())
    return ids


def download_game_level(optional: bool = True) -> None:
    """Phase 1: traditional box (outcomes) for all games; phase 2: summary (inactive list,
    tip time, national TV); phase 3 (optional): tracking + hustle."""
    ids = all_regular_season_game_ids()
    phases = [("trad", [box_traditional_v3]), ("summary", [box_summary_v3])]
    if optional:
        phases.append(("optional", [box_playertrack_v3, box_hustle_v2]))
    for name, fns in phases:
        log.info("phase %s for %d games", name, len(ids))
        for i, g in enumerate(ids):
            for fn in fns:
                try:
                    fn(g)
                except Exception as e:
                    log.error("%s %s failed: %s", fn.__name__, g, e)
            if i % 250 == 0:
                log.info("%s %d/%d", name, i, len(ids))
    log.info("game-level done")


if __name__ == "__main__":
    import sys

    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("season", "all"):
        download_season_level()
    if what in ("games", "all"):
        download_game_level(optional=True)
