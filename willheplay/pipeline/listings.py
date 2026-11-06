"""Turn raw parsed rows into the `listings` table.

Steps: report publication time (D2) -> hourly-equivalent flag (D3) -> game_id join on
row's own Game Date + Matchup -> team tricode -> reason category / body part ->
PERSON_ID match (D8) -> minutes_to_tip.
"""
from __future__ import annotations

import datetime as dt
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
EXCLUDED_CATEGORIES = {"health_safety_protocols", "g_league", "suspension", "admin_other"}
NONHEALTH_PERSONAL = {"personal_reasons", "not_with_team"}

BODY_REGIONS = {
    "ankle": "ankle_foot", "foot": "ankle_foot", "toe": "ankle_foot", "heel": "ankle_foot",
    "achilles": "ankle_foot", "plantar": "ankle_foot", "midfoot": "ankle_foot", "ankle/foot": "ankle_foot",
    "knee": "knee", "patella": "knee", "patellar": "knee", "acl": "knee", "mcl": "knee", "meniscus": "knee",
    "hamstring": "thigh_hip_groin", "quad": "thigh_hip_groin", "quadriceps": "thigh_hip_groin",
    "thigh": "thigh_hip_groin", "hip": "thigh_hip_groin", "groin": "thigh_hip_groin",
    "adductor": "thigh_hip_groin", "glute": "thigh_hip_groin", "gluteal": "thigh_hip_groin",
    "hip flexor": "thigh_hip_groin", "pelvis": "thigh_hip_groin", "abductor": "thigh_hip_groin",
    "calf": "lower_leg", "shin": "lower_leg", "tibia": "lower_leg", "fibula": "lower_leg", "leg": "lower_leg",
    "lower leg": "lower_leg", "soleus": "lower_leg",
    "back": "back_core", "lower back": "back_core", "lumbar": "back_core", "spine": "back_core",
    "oblique": "back_core", "abdominal": "back_core", "abdomen": "back_core", "core": "back_core",
    "rib": "back_core", "ribs": "back_core", "chest": "back_core", "side": "back_core", "sternum": "back_core",
    "upper back": "back_core", "thoracic": "back_core", "sacroiliac": "back_core", "tailbone": "back_core",
    "shoulder": "upper_extremity", "elbow": "upper_extremity", "wrist": "upper_extremity",
    "hand": "upper_extremity", "finger": "upper_extremity", "thumb": "upper_extremity",
    "forearm": "upper_extremity", "arm": "upper_extremity", "bicep": "upper_extremity",
    "biceps": "upper_extremity", "tricep": "upper_extremity", "triceps": "upper_extremity",
    "pinky": "upper_extremity", "index finger": "upper_extremity", "ring finger": "upper_extremity",
    "middle finger": "upper_extremity", "collarbone": "upper_extremity", "clavicle": "upper_extremity",
    "head": "head_neck", "neck": "head_neck", "face": "head_neck", "nose": "head_neck", "eye": "head_neck",
    "jaw": "head_neck", "mouth": "head_neck", "tooth": "head_neck", "teeth": "head_neck", "lip": "head_neck",
    "orbital": "head_neck", "ear": "head_neck", "concussion": "head_neck", "cervical": "head_neck",
}
_SIDES = re.compile(r"^(left|right|bilateral|lt|rt)\s+", re.I)


def classify_reason(reason: str | None) -> tuple[str, str | None, str | None]:
    """Return (reason_category, body_part, body_region) from raw reason text."""
    if reason is None or (isinstance(reason, float) and np.isnan(reason)) or not str(reason).strip():
        return "missing", None, None
    r = str(reason).strip()
    k = _k(r)
    if "healthandsafety" in k or "healthsafety" in k or ("protocol" in k and "concussion" not in k):
        return "health_safety_protocols", None, None
    if "gleague" in k:
        return "g_league", None, None
    if "suspension" in k or "suspended" in k:
        return "suspension", None, None
    if "notyetsubmitted" in k:
        return "not_yet_submitted", None, None
    if "tradepending" in k or "trade" == k or "tradepend" in k or "leaguedecision" in k or "twoway" in k \
            or "contract" in k or "administrative" in k:
        return "admin_other", None, None
    if "personal" in k or "familymatter" in k or "bereavement" in k:
        return "personal_reasons", None, None
    if "notwithteam" in k:
        return "not_with_team", None, None
    # Injury/Illness - <part>; <diagnosis>
    m = re.match(r"\s*Injury\s*/\s*Illness\s*-\s*(.*)$", r, re.I)
    if m:
        rest = m.group(1)
        parts = [p.strip() for p in rest.split(";")]
        part = parts[0] if parts else ""
        diag = " ".join(parts[1:]).lower()
        pk = _k(part)
        if pk in ("illness", "na", "") and ("illness" in diag or "covid" in diag or "sick" in diag
                                             or "flu" in diag or "virus" in diag or "gastro" in diag
                                             or pk == "illness"):
            return "illness", None, "illness"
        if "injurymanagement" in _k(diag) or "loadmanagement" in _k(diag):
            cat = "injury_management"
        elif pk == "rest" or _k(diag) == "rest":
            return "rest", None, None
        elif "concussion" in _k(rest):
            return "injury", "concussion", "head_neck"
        else:
            cat = "injury"
        bp = _SIDES.sub("", part.strip()).strip().lower()
        if bp in ("n/a", "na", ""):
            bp = None
        region = None
        if bp:
            region = BODY_REGIONS.get(bp)
            if region is None:
                for w in sorted(BODY_REGIONS, key=len, reverse=True):
                    if re.search(rf"\b{re.escape(w)}\b", bp):
                        region = BODY_REGIONS[w]
                        break
            region = region or "other"
        return cat, bp, region
    if k.startswith("rest"):
        return "rest", None, None
    if "concussion" in k:
        return "injury", "concussion", "head_neck"
    if "illness" in k:
        return "illness", None, "illness"
    if "reconditioning" in k or "returntocompetition" in k:
        return "injury", None, "other"
    if "injurymanagement" in k:
        return "injury_management", None, None
    return "other_unclassified", None, None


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
                    rf"(jr\.?|sr\.?|\bii\b|\biii\b|\biv\b|[a-z](ii|iii|iv))\s*$", raw_last, re.I):
                last = last[: -len(suf)]
                break
    return first + last


def nba_name_key(first: str, last: str) -> str:
    return name_key(f"{last}, {first}")


# ----------------------------------------------------------------- reports
def build_reports() -> pd.DataFrame:
    rl = pd.read_csv(INTERIM / "reports_log.csv", dtype=str).drop_duplicates("filename", keep="last")
    meta = pd.read_csv(INTERIM / "parse_meta.csv", dtype={"report_id": str})
    rep = rl.merge(meta, left_on="filename", right_on="report_id", how="left")
    rep["report_id"] = rep["filename"]
    rep["header_time_et"] = pd.to_datetime(rep.header_time).dt.tz_localize(ET, ambiguous="NaT",
                                                                            nonexistent="shift_forward")
    rep["last_modified_et"] = pd.to_datetime(rep.last_modified, utc=True, errors="coerce").dt.tz_convert(ET)
    delta = (rep.last_modified_et - rep.header_time_et).dt.total_seconds() / 60
    rep["lm_minus_header_min"] = delta
    # header time can be NaT (ambiguous DST fall-back hour) -> trust Last-Modified alone there
    ok = rep.last_modified_et.notna() & (delta.between(-5, 180) | rep.header_time_et.isna())
    rep["report_published_et"] = rep.last_modified_et.where(ok, rep.header_time_et)
    rep["pubtime_source"] = np.where(ok, "last_modified", np.where(rep.header_time_et.notna(), "header", "none"))
    # slot time (ET) from filename
    rep["slot_et"] = pd.to_datetime(rep.slot_date + " " + rep.slot_time).dt.tz_localize(
        ET, ambiguous="NaT", nonexistent="shift_forward")
    rep["header_minute"] = rep.header_time_et.dt.minute
    return rep


def mark_hourly_equivalent(rep: pd.DataFrame, switch_date: dt.date) -> pd.DataFrame:
    """D3: hourly-era reports are all kept; in the 15-minute era keep the report whose
    header minute equals the modal header minute of the hourly era in the same season."""
    rep = rep.copy()
    rep["season"] = rep.slot_date.map(season_of_date)
    ok = rep.http_status == "200"
    hourly = ok & (rep.url_format == "hourly")
    modal = rep[hourly].groupby("season").header_minute.agg(lambda s: s.mode().iat[0] if len(s) else np.nan)
    rep["hourly_equivalent"] = False
    rep.loc[hourly, "hourly_equivalent"] = True
    q = ok & (rep.url_format == "quarter")
    rep.loc[q, "hourly_equivalent"] = rep.loc[q].apply(
        lambda r: r.header_minute == modal.get(r.season, 30), axis=1)
    # an hourly-format file that exists after the switch is a duplicate stream; keep only if no quarter
    # file exists for that hour
    post = hourly & (pd.to_datetime(rep.slot_date).dt.date >= switch_date)
    if post.any():
        qhours = set(zip(rep.loc[q & rep.hourly_equivalent, "slot_date"],
                         rep.loc[q & rep.hourly_equivalent, "slot_time"].str[:2]))
        dupe = rep[post].apply(lambda r: (r.slot_date, r.slot_time[:2]) in qhours, axis=1)
        rep.loc[dupe[dupe].index, "hourly_equivalent"] = False
    return rep


def season_of_date(d: str) -> str:
    d = dt.date.fromisoformat(d)
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


# ----------------------------------------------------------------- main build
def build_listings() -> tuple[pd.DataFrame, pd.DataFrame]:
    from .download_reports import SWITCH_FILE

    switch = dt.date.fromisoformat(SWITCH_FILE.read_text().strip())
    rep = mark_hourly_equivalent(build_reports(), switch)
    raw = pd.read_parquet(INTERIM / "listings_raw.parquet")
    games = pd.read_parquet(INTERIM / "games_base.parquet")
    li = raw.merge(rep[["report_id", "report_published_et", "pubtime_source", "hourly_equivalent",
                        "url_format", "header_time_et"]], on="report_id", how="left")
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
    li["home_flag"] = li.team_code == li.home_code
    # reasons
    cls = li.reason_raw.map(classify_reason)
    li["reason_category"] = [c[0] for c in cls]
    li["body_part"] = [c[1] for c in cls]
    li["body_region"] = [c[2] for c in cls]
    li.loc[li.team_not_yet_submitted, "reason_category"] = "not_yet_submitted"
    # minutes to tip
    tip_et = li.tip_time_utc.dt.tz_convert(ET)
    li["tip_time_et"] = tip_et
    li["minutes_to_tip"] = (tip_et - li.report_published_et).dt.total_seconds() / 60
    li = match_names(li)
    return li, rep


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
