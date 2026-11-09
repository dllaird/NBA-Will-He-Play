"""stats.nba.com pulls via nba_api, with raw-JSON caching, <=1 request per 1.6 s and retries.

Every raw response is cached under data/build/raw/nba_api/<endpoint>/<key>.json and never re-requested once
cached, so the download is resumable and idempotent. Only what the dataset uses is fetched:
  season level  league game logs (teams, players), player game logs, all-players list, schedule
  game level    traditional box score (minutes played) and box score summary (exact tip time)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .config import RAW_NBA, SEASONS
from .util import RateLimiter, get_logger

log = get_logger("willheplay.nba_data")
_rl = RateLimiter(1.6)  # stats.nba.com throttles bursts of ~1 request per second


def _cache_path(endpoint: str, key: str) -> Path:
    d = RAW_NBA / endpoint
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def cached_call(endpoint: str, key: str, factory, retries: int = 10) -> dict:
    """Return the cached response, or call factory() (an nba_api endpoint) and cache its get_dict()."""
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
        except Exception as e:  # network errors / throttling
            err = e
            back = min(900, 30 * 2 ** attempt)
            log.warning("%s %s attempt %d failed: %s; sleeping %ds", endpoint, key, attempt + 1, e, back)
            time.sleep(back)
    raise RuntimeError(f"{endpoint} {key} failed after {retries} attempts: {err}")


def resultset_df(d: dict, idx: int = 0) -> pd.DataFrame:
    rs = d.get("resultSets") or d.get("resultSet")
    if isinstance(rs, dict):
        rs = [rs]
    return pd.DataFrame(rs[idx]["rowSet"], columns=rs[idx]["headers"])


# ---------------------------------------------------------------- season level
def league_game_log(season: str, who: str = "T") -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog
    d = cached_call("leaguegamelog", f"{season}_RegularSeason_{who}",
                    lambda: leaguegamelog.LeagueGameLog(season=season, season_type_all_star="Regular Season",
                                                        player_or_team_abbreviation=who, timeout=90))
    return resultset_df(d)


def player_game_logs(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import playergamelogs
    d = cached_call("playergamelogs", f"{season}_Base",
                    lambda: playergamelogs.PlayerGameLogs(season_nullable=season, season_type_nullable="Regular Season",
                                                          measure_type_player_game_logs_nullable="Base", timeout=120))
    return resultset_df(d)


def common_all_players(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import commonallplayers
    d = cached_call("commonallplayers", season,
                    lambda: commonallplayers.CommonAllPlayers(season=season, is_only_current_season=0, timeout=90))
    return resultset_df(d)


def schedule_league(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import scheduleleaguev2
    d = cached_call("scheduleleaguev2", season, lambda: scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=90))
    rows = []
    for gd in d["leagueSchedule"]["gameDates"]:
        for g in gd["games"]:
            r = {k: v for k, v in g.items() if not isinstance(v, (dict, list))}
            r["home_team_id"] = g["homeTeam"]["teamId"]
            r["away_team_id"] = g["awayTeam"]["teamId"]
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- game level
def box_traditional_v3(game_id: str) -> dict:
    from nba_api.stats.endpoints import boxscoretraditionalv3
    return cached_call("boxscoretraditionalv3", game_id,
                       lambda: boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60))


def box_summary_v3(game_id: str) -> dict:
    """Optional (exact tip time, inactive list). A few games never get one (the API returns an empty body), so
    give up after 3 tries; the build then falls back to the schedule's tip time."""
    from nba_api.stats.endpoints import boxscoresummaryv3
    return cached_call("boxscoresummaryv3", game_id,
                       lambda: boxscoresummaryv3.BoxScoreSummaryV3(game_id=game_id, timeout=60), retries=3)


# ---------------------------------------------------------------- stage driver
def download_season_level() -> None:
    for s in SEASONS:
        league_game_log(s, "T")
        league_game_log(s, "P")
        player_game_logs(s)
        common_all_players(s)
        schedule_league(s)
        log.info("season-level done %s", s)


def all_regular_season_game_ids() -> list[str]:
    return [g for s in SEASONS for g in sorted(league_game_log(s, "T").GAME_ID.astype(str).unique())]


def download_game_level() -> None:
    ids = all_regular_season_game_ids()
    for i, g in enumerate(ids):
        for fn in (box_traditional_v3, box_summary_v3):
            try:
                fn(g)
            except Exception as e:
                log.error("%s %s failed: %s", fn.__name__, g, e)
        if i % 250 == 0:
            log.info("box scores %d/%d", i, len(ids))
    log.info("game-level done")
