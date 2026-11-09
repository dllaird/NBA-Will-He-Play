"""Features for every injury-report listing, and the model's training table.

features() turns matched report rows into one row per player per report per game, with the features the model
uses. The live board (willheplay.live) and the dataset build (scripts/build_dataset.py) share it.

training_table() keeps the rows the model is fitted on: Probable / Questionable / Doubtful listings (no G League
assignments) on the team's latest report at each checkpoint before tip (24 h, 12 h, 6 h, 3 h, 90 min, 30 min).
A row that is the latest report at several checkpoints appears once per checkpoint.

Leakage rule: every feature uses only reports published at or before the row's report and only games that
tipped strictly before the row's game. `played` / `minutes_played` are the only post-game columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHECKPOINTS = {"T24h": 24, "T12h": 12, "T6h": 6, "T3h": 3, "T90m": 1.5, "T30m": 0.5}
RANK = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Probable": 3, "Available": 4}
HEALTH = ["injury", "illness", "injury_management", "rest"]
MODEL_STATUSES = ["Probable", "Questionable", "Doubtful"]

COLUMNS = ["season", "game_id", "game_date", "tip_time_utc", "report_id", "report_time_utc", "team_code",
           "person_id", "player_name", "status", "reason_raw", "reason_category", "trend", "hours_to_tip",
           "hours_on_report", "streak", "prev_game", "min_avg_last10", "q_listed_before", "q_played_before",
           "back_to_back", "played", "minutes_played"]


def prepare_listings(li: pd.DataFrame) -> pd.DataFrame:
    """Keep pre-tip player rows matched to a game, a team and a person; one row per report-game-player.
    COVID listings (health and safety protocols, COVID recovery) are dropped as if they were never on the report,
    so they are neither modelled nor counted in any player's listing history."""
    li = li[li.game_id.notna() & (li.minutes_to_tip > 0) & ~li.team_not_yet_submitted.astype(bool)
            & li.person_id.notna() & li.team_code.notna() & li.status.isin(list(RANK))
            & (li.reason_category != "health_safety_protocols")].copy()
    li["person_id"] = li.person_id.astype(int)
    li["report_time_utc"] = pd.to_datetime(li.report_published_et, utc=True)
    li = li.sort_values("report_time_utc").drop_duplicates(["report_id", "game_id", "person_id"], keep="last")
    return li.reset_index(drop=True)


def team_schedule(games: pd.DataFrame) -> pd.DataFrame:
    g = games[["game_id", "season", "game_date", "home", "away", "tip_time_utc"]].copy()
    g["tip_time_utc"] = pd.to_datetime(g.tip_time_utc, utc=True)
    tg = pd.concat([g.assign(team_code=g.home), g.assign(team_code=g.away)], ignore_index=True)
    tg = tg.sort_values(["team_code", "tip_time_utc"]).reset_index(drop=True)
    tg["team_game_no"] = tg.groupby(["team_code", "season"]).cumcount() + 1
    d = pd.to_datetime(tg.game_date)
    tg["back_to_back"] = (d - d.groupby([tg.team_code, tg.season]).shift(1)).dt.days.eq(1).astype(int)
    return tg[["game_id", "team_code", "tip_time_utc", "team_game_no", "back_to_back"]]


def features(li: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """li: matched report rows (report_id, report_published_et, game_id, season, game_date, team_code,
    player_name_raw, person_id, status, reason_raw, reason_category, team_not_yet_submitted, minutes_to_tip);
    games: game_id, season, game_date, home, away, tip_time_utc; box: game_id, person_id, seconds, played."""
    li = prepare_listings(li)
    li = li.drop(columns=[c for c in ("tip_time_utc",) if c in li]).merge(
        team_schedule(games), on=["game_id", "team_code"], how="inner")
    li["hours_to_tip"] = li.minutes_to_tip / 60
    first = li.groupby(["game_id", "person_id"]).minutes_to_tip.transform("max")
    li["hours_on_report"] = (first - li.minutes_to_tip) / 60           # since the first listing for this game

    # ---- team reports: a report covers a team for a game if the team has at least one player row in it
    tr = li[["game_id", "team_code", "report_id", "report_time_utc"]].drop_duplicates(["game_id", "team_code", "report_id"])
    tr = tr.sort_values("report_time_utc")

    # ---- trend: status now vs at the previous checkpoint (the next checkpoint further from tip)
    anchors = np.array(sorted(CHECKPOINTS.values()))
    h = li.hours_to_tip.values
    nxt = np.array([anchors[anchors > x + 1e-9].min() if (anchors > x + 1e-9).any() else np.nan for x in h])
    li["_ck_time"] = li.tip_time_utc - pd.to_timedelta(nxt * 3600, unit="s")
    has_ck = li._ck_time.notna()
    left = li.loc[has_ck, ["game_id", "team_code", "person_id", "_ck_time"]].reset_index().sort_values("_ck_time")
    m = pd.merge_asof(left, tr.rename(columns={"report_time_utc": "_ck_time", "report_id": "ck_report"}),
                      on="_ck_time", by=["game_id", "team_code"], direction="backward")
    st = li[["report_id", "game_id", "person_id", "status"]].rename(columns={"report_id": "ck_report", "status": "ck_status"})
    m = m.merge(st, on=["ck_report", "game_id", "person_id"], how="left")
    li["prev_status"] = "none"
    li.loc[m["index"].values, "prev_status"] = np.where(m.ck_report.isna(), "none", m.ck_status.fillna("Not listed"))
    pr, cr = li.prev_status.map(RANK), li.status.map(RANK)
    li["trend"] = np.select([pr.isna(), pr < cr, pr > cr], ["Newly listed", "Upgraded", "Downgraded"], "Unchanged")

    # ---- checkpoint flags: this row is on the team's latest report at or before tip - checkpoint
    for a, hrs in CHECKPOINTS.items():
        ok = tr.merge(li[["game_id", "team_code", "tip_time_utc"]].drop_duplicates(["game_id", "team_code"]),
                      on=["game_id", "team_code"])
        ok = ok[ok.report_time_utc <= ok.tip_time_utc - pd.Timedelta(hours=hrs)]
        last = ok.sort_values("report_time_utc").groupby(["game_id", "team_code"]).report_id.last()
        key = pd.MultiIndex.from_frame(li[["game_id", "team_code"]])
        li[f"at_{a}"] = (last.reindex(key).values == li.report_id.values).astype(int)

    # ---- outcome
    bx = box[["game_id", "person_id", "seconds", "played"]].copy()
    bx["person_id"] = bx.person_id.astype(int)
    bx["played"] = bx.played.astype(bool)
    li = li.merge(bx.drop_duplicates(["game_id", "person_id"]), on=["game_id", "person_id"], how="left")
    li["played"] = li.played.fillna(False).astype(int)
    li["minutes_played"] = (li.seconds.fillna(0) / 60).round(2)

    # ---- player history over earlier games (G League assignments don't count)
    gl = li[li.reason_category != "g_league"]
    pgm = gl.groupby(["game_id", "person_id", "team_code"]).agg(
        tip=("tip_time_utc", "first"), season=("season", "first"), team_game_no=("team_game_no", "first"),
        played=("played", "first")).reset_index()
    hl = gl[gl.reason_category.isin(HEALTH) & (gl.status == "Questionable")]
    pgm["qever"] = pd.MultiIndex.from_frame(pgm[["game_id", "person_id"]]).isin(
        hl.groupby(["game_id", "person_id"]).size().index).astype(int)
    pgm = pgm.sort_values(["person_id", "tip"]).reset_index(drop=True)
    qp = pgm.qever * pgm.played
    pgm["q_listed_before"] = pgm.groupby("person_id").qever.cumsum() - pgm.qever
    pgm["q_played_before"] = qp.groupby(pgm.person_id).cumsum() - qp
    # listing streak: consecutive team games this season he was listed for (this one included)
    pgm = pgm.sort_values(["person_id", "team_code", "season", "team_game_no"]).reset_index(drop=True)
    run = pgm.groupby(["person_id", "team_code", "season"]).team_game_no.diff().ne(1).cumsum()
    pgm["streak"] = pgm.groupby(run).cumcount() + 1
    prev_played = pgm.groupby(run).played.shift(1)
    pgm["prev_game"] = np.where(pgm.streak < 2, "not_listed", np.where(prev_played == 1, "listed_played", "listed_sat"))

    # recent minutes: mean of his last 10 games played, all tipping strictly before this game
    pb = box[box.played.astype(bool)][["game_id", "person_id", "seconds"]].copy()
    pb["person_id"] = pb.person_id.astype(int)
    pb = pb.merge(games[["game_id", "tip_time_utc"]], on="game_id")
    pb["tip"] = pd.to_datetime(pb.tip_time_utc, utc=True)
    pb = pb.sort_values(["person_id", "tip"])
    pb["min_avg_last10"] = pb.groupby("person_id").seconds.transform(lambda s: (s / 60).rolling(10, min_periods=1).mean())
    asof = pd.merge_asof(pgm[["game_id", "person_id", "tip"]].drop_duplicates(["game_id", "person_id"]).sort_values("tip"),
                         pb[["person_id", "tip", "min_avg_last10"]].sort_values("tip"),
                         on="tip", by="person_id", direction="backward", allow_exact_matches=False)
    pgm = pgm.merge(asof[["game_id", "person_id", "min_avg_last10"]], on=["game_id", "person_id"], how="left")
    hist = ["q_listed_before", "q_played_before", "streak", "prev_game", "min_avg_last10"]
    li = li.merge(pgm[["game_id", "person_id", "team_code"] + hist], on=["game_id", "person_id", "team_code"], how="left")
    li["streak"] = li.streak.fillna(1).astype(int)                     # G League-only rows
    li["prev_game"] = li.prev_game.fillna("not_listed")
    for c in ["q_listed_before", "q_played_before"]:
        li[c] = li[c].fillna(0).astype(int)

    li = li.rename(columns={"player_name_raw": "player_name"})
    li = li.sort_values(["tip_time_utc", "game_id", "team_code", "person_id", "report_time_utc"]).reset_index(drop=True)
    for c in ["hours_to_tip", "hours_on_report", "min_avg_last10"]:
        li[c] = li[c].round(4)
    return li[COLUMNS + [f"at_{a}" for a in CHECKPOINTS]]


def in_scope(d: pd.DataFrame) -> pd.Series:
    """Listings the model scores: Probable, Questionable or Doubtful, other than G League assignments."""
    return d.status.isin(MODEL_STATUSES) & (d.reason_category != "g_league")


def training_table(rows: pd.DataFrame) -> pd.DataFrame:
    """In-scope rows at the six checkpoints, stacked, with a `checkpoint` column."""
    out = pd.concat([rows[(rows[f"at_{a}"] == 1) & in_scope(rows)].assign(checkpoint=a) for a in CHECKPOINTS],
                    ignore_index=True)
    out = out.drop(columns=[f"at_{a}" for a in CHECKPOINTS])
    for c in ["tip_time_utc", "report_time_utc"]:
        out[c] = pd.to_datetime(out[c], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out.sort_values(["tip_time_utc", "game_id", "team_code", "person_id", "checkpoint"]).reset_index(drop=True)
