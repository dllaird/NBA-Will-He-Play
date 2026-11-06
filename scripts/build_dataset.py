"""Rebuild data/dataset/will_he_play.csv from public sources.

Stages (each is cached and resumable; re-running skips work already done):
  download  NBA official injury report PDFs (ak-static.cms.nba.com) and stats.nba.com data
            (schedule, game logs, box scores, player lists) for the seasons in config.SEASONS
  parse     extract every row of every PDF
  build     games + box scores, then match report rows to games, teams and players
  dataset   one row per player per injury report -> data/dataset/will_he_play.csv

Usage (from the repository root):
  python scripts/build_dataset.py                       # all stages
  python scripts/build_dataset.py --stage dataset       # just the final table from data/interim + data/processed
  python scripts/build_dataset.py --stage dataset --source-dir <dir>
        # build the table from another checkout's processed outputs, i.e. a directory containing
        # processed/listings.parquet, interim/games_base.parquet and interim/box_players.parquet

A full download is large (tens of thousands of PDFs, ~6,000 box scores) and is rate limited to about
one request per second per host, so it takes days on the first run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from willheplay.pipeline.config import DATASET, INTERIM, PROCESSED, ensure_build_dirs  # noqa: E402


def stage_download() -> None:
    from willheplay.pipeline import download_reports, nba_data
    nba_data.download_season_level()
    download_reports.run()
    nba_data.download_game_level(optional=False)


def stage_parse() -> None:
    from willheplay.pipeline import parse_all
    parse_all.run()


def stage_build() -> None:
    from willheplay.pipeline import build_nba
    from willheplay.pipeline.listings import build_listings
    build_nba.run()
    li, _ = build_listings()
    keep = ["report_id", "report_published_et", "hourly_equivalent", "game_id", "season", "game_date_iso", "team_code",
            "player_name_raw", "person_id", "status", "reason_raw", "reason_category", "team_not_yet_submitted",
            "minutes_to_tip"]
    li[keep].rename(columns={"game_date_iso": "game_date"}).to_parquet(PROCESSED / "listings.parquet", index=False)


def stage_dataset(source_dir: Path | None) -> Path:
    from willheplay.dataset import build
    base_p = (source_dir / "processed") if source_dir else PROCESSED
    base_i = (source_dir / "interim") if source_dir else INTERIM
    cols = ["report_id", "report_published_et", "hourly_equivalent", "game_id", "season", "game_date", "team_code",
            "player_name_raw", "person_id", "status", "reason_raw", "reason_category", "team_not_yet_submitted",
            "minutes_to_tip"]
    li = pd.read_parquet(base_p / "listings.parquet", columns=cols)
    games = pd.read_parquet(base_i / "games_base.parquet")
    box = pd.read_parquet(base_i / "box_players.parquet")
    out = build(li, games, box)
    DATASET.mkdir(parents=True, exist_ok=True)
    path = DATASET / "will_he_play.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}  rows={len(out):,}  in_model={int(out.in_model.sum()):,}  "
          f"checkpoint rows={int(out.filter(like='at_T').max(axis=1).sum()):,}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["download", "parse", "build", "dataset", "all"], default="all")
    ap.add_argument("--source-dir", type=Path, help="data directory of an existing build (for --stage dataset)")
    a = ap.parse_args()
    if a.stage in ("download", "parse", "build", "all"):
        ensure_build_dirs()                       # intermediate files live in data/build/ (gitignored)
    if a.stage in ("download", "all"):
        stage_download()
    if a.stage in ("parse", "all"):
        stage_parse()
    if a.stage in ("build", "all"):
        stage_build()
    if a.stage in ("dataset", "all"):
        stage_dataset(a.source_dir)


if __name__ == "__main__":
    main()
