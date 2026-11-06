"""Build the Will-He-Play dataset: one row per player per injury report (per game).

Inputs (produced by the pipeline stages in scripts/build_dataset.py):
  listings : every parsed injury-report row matched to a game and a player
             (report_id, report_published_et, game_id, season, team_code, person_id, player_name_raw,
              status, reason_raw, reason_category, minutes_to_tip, team_not_yet_submitted, hourly_equivalent)
  games    : regular-season games (game_id, season, game_date, home, away, tip_time_utc)
  box      : box-score rows (game_id, person_id, team, seconds, played)

Leakage rule: every feature uses only reports published at or before the row's report and only games
that tipped strictly before the row's game. `played` / `minutes_played` are the only post-game columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANCHORS_H = {"T24h": 24, "T12h": 12, "T6h": 6, "T3h": 3, "T90m": 1.5, "T30m": 0.5}
HEALTH = ["injury", "illness", "injury_management", "rest"]
RANK = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Probable": 3, "Available": 4}
MODEL_STATUSES = ["Questionable", "Probable", "Doubtful"]


def _logit(p):
    return np.log(p / (1 - p))


def prepare_listings(li: pd.DataFrame) -> pd.DataFrame:
    """Keep pre-tip player rows matched to a game, a team and a person; one row per report-game-player."""
    li = li[li.game_id.notna() & (li.minutes_to_tip > 0) & ~li.team_not_yet_submitted.astype(bool)
            & li.person_id.notna() & li.team_code.notna() & li.status.isin(list(RANK))].copy()
    li["person_id"] = li.person_id.astype(int)
    li["report_time_utc"] = pd.to_datetime(li.report_published_et, utc=True)
    li = li.sort_values("report_time_utc").drop_duplicates(["report_id", "game_id", "person_id"], keep="last")
    return li.reset_index(drop=True)


def team_schedule(games: pd.DataFrame) -> pd.DataFrame:
    g = games[["game_id", "season", "game_date", "home", "away", "tip_time_utc"]].copy()
    g["tip_time_utc"] = pd.to_datetime(g.tip_time_utc, utc=True)
    tg = pd.concat([g.assign(team_code=g.home, opponent=g.away, home_flag=1),
                    g.assign(team_code=g.away, opponent=g.home, home_flag=0)], ignore_index=True)
    tg = tg.sort_values(["team_code", "tip_time_utc"]).reset_index(drop=True)
    tg["team_game_no"] = tg.groupby(["team_code", "season"]).cumcount() + 1
    d = pd.to_datetime(tg.game_date)
    tg["back_to_back"] = (d - d.groupby([tg.team_code, tg.season]).shift(1)).dt.days.eq(1).astype(int)
    return tg[["game_id", "season", "team_code", "opponent", "home_flag", "tip_time_utc", "team_game_no", "back_to_back"]]


def build(li: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    li = prepare_listings(li)
    tg = team_schedule(games)
    li = li.merge(tg.drop(columns="season"), on=["game_id", "team_code"], how="inner")
    li["hours_to_tip"] = li.minutes_to_tip / 60

    # ---- hours on the report: since the player's first listing for this game
    first = li.groupby(["game_id", "person_id"]).minutes_to_tip.transform("max")
    li["hours_on_report"] = (first - li.minutes_to_tip) / 60

    # ---- team reports: a report covers a team for a game if the team has at least one player row in it
    tr = li[["game_id", "team_code", "report_id", "report_time_utc"]].drop_duplicates(["game_id", "team_code", "report_id"])
    tr = tr.sort_values("report_time_utc")

    # ---- status at the previous checkpoint (the next anchor further from tip than this report)
    anchors = np.array(sorted(ANCHORS_H.values()))
    h = li.hours_to_tip.values
    nxt = np.array([anchors[anchors > x + 1e-9].min() if (anchors > x + 1e-9).any() else np.nan for x in h])
    li["_ck_time"] = li.tip_time_utc - pd.to_timedelta(nxt * 3600, unit="s")
    has_ck = li._ck_time.notna()
    left = li.loc[has_ck, ["game_id", "team_code", "person_id", "_ck_time"]].reset_index().sort_values("_ck_time")
    m = pd.merge_asof(left, tr.rename(columns={"report_time_utc": "_ck_time", "report_id": "ck_report"}),
                      on="_ck_time", by=["game_id", "team_code"], direction="backward")
    st = li[["report_id", "game_id", "person_id", "status"]].rename(columns={"report_id": "ck_report", "status": "ck_status"})
    m = m.merge(st, on=["ck_report", "game_id", "person_id"], how="left")
    m["prev_status"] = np.where(m.ck_report.isna(), "none", m.ck_status.fillna("Not listed"))
    li["prev_status"] = "none"
    li.loc[m["index"].values, "prev_status"] = m.prev_status.values
    pr = li.prev_status.map(RANK)
    cr = li.status.map(RANK)
    li["trend"] = np.select([pr.isna(), pr < cr, pr > cr], ["Newly listed", "Upgraded", "Downgraded"], "Unchanged")

    # ---- checkpoint flags: the team's latest report at or before tip - anchor contains this row
    for a, hrs in ANCHORS_H.items():
        ok = tr.merge(tg[["game_id", "team_code", "tip_time_utc"]], on=["game_id", "team_code"])
        ok = ok[ok.report_time_utc <= ok.tip_time_utc - pd.Timedelta(hours=hrs)]
        last = ok.sort_values("report_time_utc").groupby(["game_id", "team_code"]).report_id.last()
        key = pd.MultiIndex.from_frame(li[["game_id", "team_code"]])
        li[f"at_{a}"] = (last.reindex(key).values == li.report_id.values).astype(int)

    # ---- box score outcome
    bx = box[["game_id", "person_id", "seconds", "played"]].copy()
    bx["person_id"] = bx.person_id.astype(int)
    bx["played"] = bx.played.astype(bool)
    bx = bx.drop_duplicates(["game_id", "person_id"])
    li = li.merge(bx, on=["game_id", "person_id"], how="left")
    li["played"] = li.played.fillna(False).astype(int)
    li["minutes_played"] = (li.seconds.fillna(0) / 60).round(2)

    # ---- player-game level history (strictly earlier games only)
    gl = li[li.reason_category != "g_league"]
    pgm = gl.groupby(["game_id", "person_id", "team_code"]).agg(
        tip=("tip_time_utc", "first"), season=("season", "first"), team_game_no=("team_game_no", "first"),
        played=("played", "first")).reset_index()
    hl = gl[gl.reason_category.isin(HEALTH)]
    q = hl[hl.status == "Questionable"].groupby(["game_id", "person_id"]).size()
    p = hl[hl.status == "Probable"].groupby(["game_id", "person_id"]).size()
    k = pd.MultiIndex.from_frame(pgm[["game_id", "person_id"]])
    pgm["qever"] = k.isin(q.index).astype(int)
    pgm["pever"] = k.isin(p.index).astype(int)
    pgm = pgm.sort_values(["person_id", "tip"]).reset_index(drop=True)
    g = pgm.groupby("person_id")
    pgm["q_listed_before"] = g.qever.cumsum() - pgm.qever
    pgm["q_played_before"] = (pgm.qever * pgm.played).groupby(pgm.person_id).cumsum() - pgm.qever * pgm.played
    pgm["p_listed_before"] = g.pever.cumsum() - pgm.pever
    pgm["p_played_before"] = (pgm.pever * pgm.played).groupby(pgm.person_id).cumsum() - pgm.pever * pgm.played
    # listing streak over the team's games this season (current game included)
    pgm = pgm.sort_values(["person_id", "team_code", "season", "team_game_no"]).reset_index(drop=True)
    gap = pgm.groupby(["person_id", "team_code", "season"]).team_game_no.diff().ne(1)
    run = gap.cumsum()
    pgm["streak"] = pgm.groupby(run).cumcount() + 1
    # previous team game: listed and played / listed and sat (only if listed then, i.e. streak >= 2)
    prev_played = pgm.groupby(run).played.shift(1)
    pgm["prev_game"] = np.where(pgm.streak < 2, "not_listed", np.where(prev_played == 1, "listed_played", "listed_sat"))

    # recent minutes: mean of the last 10 games played, through the last game strictly before this tip
    pb = box[box.played.astype(bool)][["game_id", "person_id", "seconds"]].copy()
    pb["person_id"] = pb.person_id.astype(int)
    pb = pb.merge(games[["game_id", "tip_time_utc"]], on="game_id")
    pb["tip"] = pd.to_datetime(pb.tip_time_utc, utc=True)
    pb = pb.sort_values(["person_id", "tip"])
    pb["min_avg_last10"] = pb.groupby("person_id").seconds.transform(lambda s: (s / 60).rolling(10, min_periods=1).mean())
    asof = pd.merge_asof(pgm[["game_id", "person_id", "tip"]].sort_values("tip"),
                         pb[["person_id", "tip", "min_avg_last10"]].sort_values("tip"),
                         on="tip", by="person_id", direction="backward", allow_exact_matches=False)
    pgm = pgm.merge(asof[["game_id", "person_id", "min_avg_last10"]], on=["game_id", "person_id"], how="left")
    hist_cols = ["q_listed_before", "q_played_before", "p_listed_before", "p_played_before", "streak", "prev_game",
                 "min_avg_last10"]
    li = li.merge(pgm[["game_id", "person_id"] + hist_cols], on=["game_id", "person_id"], how="left")
    li["streak"] = li.streak.fillna(1).astype(int)          # G League-only rows
    li["prev_game"] = li.prev_game.fillna("not_listed")
    for c in ["q_listed_before", "q_played_before", "p_listed_before", "p_played_before"]:
        li[c] = li[c].fillna(0).astype(int)

    # ---- model-ready features
    li["log_hours_to_tip"] = np.log(np.maximum(li.hours_to_tip, 0.5))
    li["log_streak"] = np.log1p(li.streak)
    li["minutes_missing"] = li.min_avg_last10.isna().astype(int)
    li["minutes_z"] = ((li.min_avg_last10 - 20) / 10).fillna(0)
    li["log_hours_on_report"] = np.log1p(li.hours_on_report)
    li["q_record"] = _logit((li.q_played_before + 4 * 0.55) / (li.q_listed_before + 4))
    li["p_record"] = _logit((li.p_played_before + 4 * 0.90) / (li.p_listed_before + 4))
    li["reason"] = np.where(li.reason_category.isin(HEALTH), li.reason_category, "other")
    li["in_model"] = (li.status.isin(MODEL_STATUSES) & li.reason_category.isin(HEALTH)).astype(int)

    li = li.sort_values(["tip_time_utc", "game_id", "team_code", "person_id", "report_time_utc"]).reset_index(drop=True)
    li["row_id"] = np.arange(1, len(li) + 1)
    fmt = lambda s: s.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    li["tip_time_utc"] = fmt(li.tip_time_utc)
    li["report_time_utc"] = fmt(li.report_time_utc)
    cols = ["row_id", "season", "game_id", "game_date", "tip_time_utc", "report_id", "report_time_utc", "hourly_equivalent",
            "team_code", "opponent", "home_flag", "person_id", "player_name_raw",
            "status", "reason_raw", "reason_category", "reason", "prev_status", "trend",
            "hours_to_tip", "hours_on_report",
            "streak", "prev_game", "min_avg_last10", "q_listed_before", "q_played_before", "p_listed_before",
            "p_played_before", "back_to_back",
            "log_hours_to_tip", "log_streak", "minutes_z", "minutes_missing", "log_hours_on_report", "q_record", "p_record",
            ] + [f"at_{a}" for a in ANCHORS_H] + ["in_model", "played", "minutes_played"]
    out = li[cols].rename(columns={"player_name_raw": "player_name", "home_flag": "home"})
    for c in ["hours_to_tip", "hours_on_report", "min_avg_last10", "log_hours_to_tip", "log_streak", "minutes_z",
              "log_hours_on_report", "q_record", "p_record"]:
        out[c] = out[c].round(4)
    return out
