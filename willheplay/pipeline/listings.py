"""Turn raw parsed rows into the `listings` table.

Steps: report publication time -> game_id join on the row's own Game Date + Matchup -> team tricode ->
reason category -> PERSON_ID match -> minutes_to_tip.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from .config import AUDIT, INTERIM, ROOT
from .util import get_logger

log = get_logger("willheplay.listings")
ET = "America/New_York"

# ----------------------------------------------------------------- teams
TEAM_NAMES = {
    "atlantahawks": "ATL", "bostonceltics": "BOS", "brooklynnets": "BKN", "charlottehornets": "CHA",
    "chicagobulls": "CHI", "clevelandcavaliers": "CLE", "dallasmavericks": "DAL", "denvernuggets": "DEN",
    "detroitpistons": "DET", "goldenstatewarriors": "GSW", "houstonrockets": "HOU", "indianapacers": "IND",
    "laclippers": "LAC", "losangelesclippers": "LAC", "losangeleslakers": "LAL", "memphisgrizzlies": "MEM",
    "miamiheat": "MIA", "milwaukeebucks": "MIL", "minnesotatimberwolves": "MIN", "neworleanspelicans": "NOP",
    "newyorkknicks": "NYK", "oklahomacitythunder": "OKC", "orlandomagic": "ORL", "philadelphia76ers": "PHI",
    "phoenixsuns": "PHX", "portlandtrailblazers": "POR", "sacramentokings": "SAC", "sanantoniospurs": "SAS",
    "torontoraptors": "TOR", "utahjazz": "UTA", "washingtonwizards": "WAS",
}


def _k(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


# ----------------------------------------------------------------- reasons
def classify_reason(reason: str | None) -> str:
    """Reason category from the report's raw reason text."""
    if reason is None or (isinstance(reason, float) and np.isnan(reason)) or not str(reason).strip():
        return "missing"
    r = str(reason).strip()
    k = _k(r)
    if "healthandsafety" in k or "healthsafety" in k or ("protocol" in k and "concussion" not in k):
        return "health_safety_protocols"
    if re.search(r"covid|quarantin", k) and not re.search(r"no[nm]covid", k):   # "COVID recovery", not "Non-COVID"
        return "health_safety_protocols"
    if "gleague" in k:
        return "g_league"
    if "suspension" in k or "suspended" in k:
        return "suspension"
    if "notyetsubmitted" in k:
        return "not_yet_submitted"
    if "tradepending" in k or "trade" == k or "tradepend" in k or "leaguedecision" in k or "twoway" in k \
            or "contract" in k or "administrative" in k:
        return "admin_other"
    if "personal" in k or "familymatter" in k or "bereavement" in k:
        return "personal_reasons"
    if "notwithteam" in k:
        return "not_with_team"
    m = re.match(r"\s*Injury\s*/\s*Illness\s*-\s*(.*)$", r, re.I)       # Injury/Illness - <part>; <diagnosis>
    if m:
        rest = m.group(1)
        parts = [p.strip() for p in rest.split(";")]
        pk = _k(parts[0] if parts else "")
        diag = " ".join(parts[1:]).lower()
        if pk in ("illness", "na", "") and ("illness" in diag or "covid" in diag or "sick" in diag or "flu" in diag
                                             or "virus" in diag or "gastro" in diag or pk == "illness"):
            return "illness"
        if "injurymanagement" in _k(diag) or "loadmanagement" in _k(diag):
            return "injury_management"
        if pk == "rest" or _k(diag) == "rest":
            return "rest"
        return "injury"
    if k.startswith("rest"):
        return "rest"
    if "concussion" in k:
        return "injury"
    if "illness" in k:
        return "illness"
    if "reconditioning" in k or "returntocompetition" in k:
        return "injury"
    if "injurymanagement" in k:
        return "injury_management"
    return "other_unclassified"


# ----------------------------------------------------------------- names
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name: str | None, last_first: bool = True) -> str:
    """Normalise 'Last, First' (report) or 'First Last' (NBA) to a spaceless key 'firstlast'."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    if last_first and "," in s:
        last, first = s.split(",", 1)
        s = f"{first} {last}"
    toks = re.split(r"[\s\.]+", s)
    toks = [t for t in toks if t and re.sub(r"[^a-z0-9]", "", t) not in SUFFIXES]
    return re.sub(r"[^a-z0-9]", "", "".join(toks))


def name_key_compact(name: str | None) -> str:
    """Same as name_key but robust to suffixes glued to the surname ('OubreJr.,Kelly')."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    if "," in s:
        last, first = s.split(",", 1)
    else:
        first, last = "", s
    last = re.sub(r"[^a-z0-9]", "", last)
    first = re.sub(r"[^a-z0-9]", "", first)
    for suf in ("iii", "jr", "sr", "iv", "ii"):
        if last.endswith(suf) and len(last) > len(suf) + 2:
            # only strip if the raw text had a suffix marker (period or space) before it
            raw_last = name.split(",")[0]
            if re.search(rf"(\b|\.|\s|[a-z]){suf}\.?\s*$", raw_last, re.I) and re.search(
                    r"(jr\.?|sr\.?|\bii\b|\biii\b|\biv\b|[a-z](ii|iii|iv))\s*$", raw_last, re.I):
                last = last[: -len(suf)]
                break
    return first + last


def nba_name_key(first: str, last: str) -> str:
    return name_key(f"{last}, {first}")


# ----------------------------------------------------------------- reports
def build_reports() -> pd.DataFrame:
    """Publication time of every downloaded report: the server's Last-Modified time, unless it is missing or
    disagrees with the time printed in the report header (then the header time)."""
    rl = pd.read_csv(INTERIM / "reports_log.csv", dtype=str).drop_duplicates("filename", keep="last")
    meta = pd.read_csv(INTERIM / "parse_meta.csv", dtype={"report_id": str})
    rep = rl.merge(meta, left_on="filename", right_on="report_id", how="left")
    rep["report_id"] = rep["filename"]
    header = pd.to_datetime(rep.header_time).dt.tz_localize(ET, ambiguous="NaT", nonexistent="shift_forward")
    lm = pd.to_datetime(rep.last_modified, utc=True, errors="coerce").dt.tz_convert(ET)
    delta = (lm - header).dt.total_seconds() / 60
    # header time can be NaT (ambiguous DST fall-back hour) -> trust Last-Modified alone there
    ok = lm.notna() & (delta.between(-5, 180) | header.isna())
    rep["report_published_et"] = lm.where(ok, header)
    return rep


# ----------------------------------------------------------------- main build
def build_listings() -> pd.DataFrame:
    rep = build_reports()
    raw = pd.read_parquet(INTERIM / "listings_raw.parquet")
    games = pd.read_parquet(INTERIM / "games_base.parquet")
    li = raw.merge(rep[["report_id", "report_published_et"]], on="report_id", how="left")
    # game join on the row's own date + matchup
    li["game_date_iso"] = pd.to_datetime(li.game_date, format="%m/%d/%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    mu = li.matchup.fillna("").str.replace(" ", "").str.upper().str.split("@", expand=True)
    li["away_code"], li["home_code"] = mu[0], mu[1]
    gk = games[["game_id", "game_date", "home", "away", "tip_time_utc", "season"]].rename(
        columns={"game_date": "game_date_iso", "home": "home_code", "away": "away_code"})
    li = li.merge(gk, on=["game_date_iso", "home_code", "away_code"], how="left")
    # team tricode
    li["team_code"] = li.team.map(lambda t: TEAM_NAMES.get(_k(t)))
    bad_team = li.team_code.notna() & li.game_id.notna() & (li.team_code != li.home_code) & (
        li.team_code != li.away_code)
    li.loc[bad_team, "team_code"] = None
    li["reason_category"] = li.reason_raw.map(classify_reason)
    li.loc[li.team_not_yet_submitted, "reason_category"] = "not_yet_submitted"
    # minutes to tip
    li["minutes_to_tip"] = (li.tip_time_utc - li.report_published_et).dt.total_seconds() / 60
    return match_names(li)


def match_names(li: pd.DataFrame) -> pd.DataFrame:
    box = pd.read_parquet(INTERIM / "box_players.parquet")
    perf = pd.read_parquet(INTERIM / "perf_logs.parquet")
    # candidate (season, team, key) -> person_id from box scores + game logs
    c1 = box[["season", "team", "person_id", "first_name", "family_name"]].drop_duplicates(
        ["season", "team", "person_id"])
    c1["key"] = [nba_name_key(f, l) for f, l in zip(c1.first_name, c1.family_name)]
    c2 = perf[["SEASON_YEAR", "TEAM_ABBREVIATION", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates().rename(
        columns={"SEASON_YEAR": "season", "TEAM_ABBREVIATION": "team", "PLAYER_ID": "person_id"})
    c2["key"] = c2.PLAYER_NAME.map(lambda n: name_key(n, last_first=False))
    cand = pd.concat([c1[["season", "team", "person_id", "key"]], c2[["season", "team", "person_id", "key"]]])
    cand["person_id"] = cand.person_id.astype(int)
    cand = cand.drop_duplicates()
    team_map = cand.groupby(["season", "team", "key"]).person_id.agg(lambda s: sorted(set(s)))
    season_map = cand.groupby(["season", "key"]).person_id.agg(lambda s: sorted(set(s)))
    # league-wide player list (all seasons) as final automatic step
    from .nba_data import common_all_players
    from .config import SEASONS

    allp = pd.concat([common_all_players(s) for s in SEASONS]).drop_duplicates("PERSON_ID")
    allp["key"] = allp.DISPLAY_FIRST_LAST.map(lambda n: name_key(n, last_first=False))
    league_map = allp.groupby("key").PERSON_ID.agg(lambda s: sorted(set(int(x) for x in s)))
    ov_path = ROOT / "name_overrides.csv"
    overrides = {}
    if ov_path.exists():
        ov = pd.read_csv(ov_path, dtype=str)
        overrides = {(r.season, r.team, r.player_name_raw): int(r.person_id) for r in ov.itertuples()
                     if str(r.person_id).strip() not in ("", "nan")}

    keys = li[["season", "team_code", "player_name_raw"]].drop_duplicates().dropna(subset=["player_name_raw"])
    res = []
    for r in keys.itertuples(index=False):
        k1 = name_key(r.player_name_raw)
        k2 = name_key_compact(r.player_name_raw)
        pid, how = None, "unmatched"
        if (r.season, r.team_code, r.player_name_raw) in overrides:
            pid, how = overrides[(r.season, r.team_code, r.player_name_raw)], "override"
        else:
            for k in dict.fromkeys([k1, k2]):
                v = team_map.get((r.season, r.team_code, k))
                if v is not None and len(v) == 1:
                    pid, how = v[0], "team_season"
                    break
            if pid is None:
                for k in dict.fromkeys([k1, k2]):
                    v = season_map.get((r.season, k))
                    if v is not None and len(v) == 1:
                        pid, how = v[0], "season"
                        break
            if pid is None:
                for k in dict.fromkeys([k1, k2]):
                    v = league_map.get(k)
                    if v is not None and len(v) == 1:
                        pid, how = v[0], "league"
                        break
        res.append((r.season, r.team_code, r.player_name_raw, pid, how))
    m = pd.DataFrame(res, columns=["season", "team_code", "player_name_raw", "person_id", "match_method"])
    li = li.merge(m, on=["season", "team_code", "player_name_raw"], how="left")
    um = m[m.person_id.isna()]
    cnt = li[li.person_id.isna() & li.player_name_raw.notna()].groupby(
        ["season", "team_code", "player_name_raw"]).size().rename("n_rows").reset_index()
    um.merge(cnt, how="left").to_csv(AUDIT / "unmatched_names.csv", index=False)
    log.info("name match: %s", m.match_method.value_counts().to_dict())
    return li
