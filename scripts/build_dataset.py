"""Rebuild the model's data from public sources, from scratch.

Stages (each is cached under data/build/ and resumable; re-running skips work already done):
  download  every official injury-report PDF (ak-static.cms.nba.com) for the seasons in config.SEASONS, plus
            schedules, game logs, box scores and player lists from stats.nba.com
  parse     extract every row of every PDF
  build     games and box scores; match report rows to games, teams and players
  dataset   built from config.MODEL_SEASONS only (2021-22 onward; 2020-21 is downloaded but not used):
            data/dataset/will_he_play.csv     the training table (willheplay.dataset.training_table)
            data/dataset/player_history.csv   each player's career Questionable record (used by the live board)

Usage (from the repository root):
  python scripts/build_dataset.py                    # all stages
  python scripts/build_dataset.py --stage dataset    # one stage

The first full download is large (~30,000 PDFs and ~7,000 box scores) and rate limited to about one request
per second per host, so it takes about a day.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from willheplay.dataset import HEALTH, features, training_table  # noqa: E402
from willheplay.pipeline.config import DATASET, INTERIM, MODEL_SEASONS, PROCESSED, ensure_build_dirs  # noqa: E402

LISTING_COLS = ["report_id", "report_published_et", "game_id", "season", "game_date", "team_code", "player_name_raw",
                "person_id", "status", "reason_raw", "reason_category", "team_not_yet_submitted", "minutes_to_tip"]


def stage_download() -> None:
    from willheplay.pipeline import download_reports, nba_data
    nba_data.download_season_level()
    download_reports.run()
    nba_data.download_game_level()


def stage_parse() -> None:
    from willheplay.pipeline import parse_all
    parse_all.run()


def stage_build() -> None:
    from willheplay.pipeline import build_nba
    from willheplay.pipeline.listings import build_listings
    build_nba.run()
    li = build_listings().drop(columns="game_date").rename(columns={"game_date_iso": "game_date"})  # ISO, not the PDF's
    li[LISTING_COLS].to_parquet(PROCESSED / "listings.parquet", index=False)


def player_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Per player: games listed Questionable for a health reason, and how many of those he played."""
    r = rows[rows.reason_category != "g_league"]
    g = r.assign(q=(r.status == "Questionable") & r.reason_category.isin(HEALTH)).groupby(
        ["game_id", "person_id"]).agg(q=("q", "max"), played=("played", "max")).astype(int)
    return pd.DataFrame({"q_listed": g.q, "q_played": g.q * g.played}).groupby(level="person_id").sum().reset_index()


def stage_dataset() -> None:
    # only MODEL_SEASONS: earlier downloaded seasons feed neither the training rows nor any player-history feature
    li = pd.read_parquet(PROCESSED / "listings.parquet")
    games = pd.read_parquet(INTERIM / "games_base.parquet")
    box = pd.read_parquet(INTERIM / "box_players.parquet")
    li = li[li.season.isin(MODEL_SEASONS)]
    games = games[games.season.isin(MODEL_SEASONS)]
    box = box[box.game_id.isin(set(games.game_id))]
    rows = features(li, games, box)
    DATASET.mkdir(parents=True, exist_ok=True)
    tt = training_table(rows)
    tt.to_csv(DATASET / "will_he_play.csv", index=False)
    player_history(rows).to_csv(DATASET / "player_history.csv", index=False)
    print(f"listing rows {len(rows):,} -> training rows {len(tt):,} "
          f"({tt.game_id.nunique():,} games, seasons {tt.season.min()}..{tt.season.max()})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["download", "parse", "build", "dataset", "all"], default="all")
    a = ap.parse_args()
    ensure_build_dirs()
    for name, fn in [("download", stage_download), ("parse", stage_parse), ("build", stage_build),
                     ("dataset", stage_dataset)]:
        if a.stage in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
