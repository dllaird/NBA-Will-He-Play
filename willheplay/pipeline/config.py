"""Paths and constants for the Will-He-Play data pipeline. No secrets are stored here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # Will-He-Play/
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_REPORTS = RAW / "reports"                      # NBA official injury report PDFs
RAW_NBA = RAW / "nba_api"                          # cached stats.nba.com responses
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
DATASET = DATA / "dataset"
AUDIT = DATA / "audit"
LOGS = DATA / "logs"

for _p in (RAW_REPORTS, RAW_NBA, INTERIM, PROCESSED, DATASET, AUDIT, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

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
