"""Paths and constants for the Will-He-Play data pipeline. No secrets are stored here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # Will-He-Play/
DATA = ROOT / "data"
DATASET = DATA / "dataset"                         # the published table: data/dataset/will_he_play.csv
# everything below exists only while rebuilding from source (scripts/build_dataset.py), under data/build/
BUILD = DATA / "build"
RAW = BUILD / "raw"
RAW_REPORTS = RAW / "reports"                      # NBA official injury report PDFs
RAW_NBA = RAW / "nba_api"                          # cached stats.nba.com responses
INTERIM = BUILD / "interim"
PROCESSED = BUILD / "processed"
AUDIT = BUILD / "audit"
LOGS = BUILD / "logs"


def ensure_build_dirs() -> None:
    """Create the build directories. Called by the rebuild stages only, never on import."""
    for p in (RAW_REPORTS, RAW_NBA, INTERIM, PROCESSED, AUDIT, LOGS):
        p.mkdir(parents=True, exist_ok=True)

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]   # downloaded and parsed
MODEL_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]          # the dataset and model use only these

REPORT_BASE_URL = "https://ak-static.cms.nba.com/referee/injury/"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) will-he-play/1.0 "
    "(research dataset build; contact via repository)"
)

# politeness: seconds between requests to each host
MIN_INTERVAL_REPORTS = 1.0
MIN_INTERVAL_NBA = 1.0

# prediction checkpoints, hours before tip
ANCHORS_H = {"T24h": 24, "T12h": 12, "T6h": 6, "T3h": 3, "T90m": 1.5, "T30m": 0.5}
