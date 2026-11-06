"""Resumable, idempotent downloader for official NBA injury-report PDFs.

Every slot attempted is recorded (one row) in data/interim/reports_log.csv with
url, slot_time, http_status, last_modified, sha256, bytes, fetched_at_utc.
PDFs are cached to data/raw/reports/. A slot that already has a terminal status
(200 or 403/404) is never re-requested. Transient failures (5xx / network) are
retried with backoff a bounded number of times and logged.
"""
from __future__ import annotations

import csv
import datetime as dt
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from .config import INTERIM, MIN_INTERVAL_REPORTS, RAW_REPORTS, REPORT_BASE_URL, USER_AGENT
from .util import atomic_write_bytes, repair_csv_tail, RateLimiter, get_logger, sha256_bytes

log = get_logger("willheplay.download_reports")
LOG_CSV = INTERIM / "reports_log.csv"
FIELDS = ["url", "filename", "slot_date", "slot_time", "url_format", "http_status", "last_modified",
          "sha256", "bytes", "fetched_at_utc"]
_rl = RateLimiter(MIN_INTERVAL_REPORTS)


def hourly_name(d: dt.date, hour24: int) -> str:
    h12 = hour24 % 12 or 12
    ampm = "AM" if hour24 < 12 else "PM"
    return f"Injury-Report_{d.isoformat()}_{h12:02d}{ampm}.pdf"


def quarter_name(d: dt.date, hour24: int, minute: int) -> str:
    h12 = hour24 % 12 or 12
    ampm = "AM" if hour24 < 12 else "PM"
    return f"Injury-Report_{d.isoformat()}_{h12:02d}_{minute:02d}{ampm}.pdf"


def slots_for_date(d: dt.date, fmt: str) -> list[tuple[str, str, str]]:
    """Return [(filename, slot_time 'HH:MM' 24h ET, fmt)]."""
    out = []
    for h in range(24):
        if fmt == "hourly":
            out.append((hourly_name(d, h), f"{h:02d}:00", "hourly"))
        else:
            for m in (0, 15, 30, 45):
                out.append((quarter_name(d, h, m), f"{h:02d}:{m:02d}", "quarter"))
    return out


def load_done() -> dict[str, dict]:
    if not LOG_CSV.exists():
        return {}
    cut = repair_csv_tail(LOG_CSV)
    if cut:
        log.warning("removed %d bytes of a partial last line from %s", cut, LOG_CSV.name)
    with LOG_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # last row per filename wins
    return {r["filename"]: r for r in rows}


def _append(row: dict) -> None:
    new = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


TERMINAL = {"200", "403", "404"}


def fetch(session: requests.Session, filename: str, slot_date: dt.date, slot_time: str, fmt: str,
          done: dict[str, dict], max_attempts: int = 4) -> dict:
    prev = done.get(filename)
    if prev and prev["http_status"] in TERMINAL:
        return prev
    url = REPORT_BASE_URL + filename
    for attempt in range(max_attempts):
        _rl.wait()
        fetched = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        try:
            r = session.get(url, timeout=60)
            status = r.status_code
        except requests.RequestException as e:
            status, r = f"ERR:{type(e).__name__}", None
        row = {"url": url, "filename": filename, "slot_date": slot_date.isoformat(), "slot_time": slot_time,
               "url_format": fmt, "http_status": str(status), "last_modified": "", "sha256": "", "bytes": "",
               "fetched_at_utc": fetched}
        if r is not None and status == 200:
            content = r.content
            if not content.startswith(b"%PDF"):
                row["http_status"] = "200-notpdf"
            else:
                atomic_write_bytes(RAW_REPORTS / filename, content)
                lm = r.headers.get("Last-Modified", "")
                if lm:
                    try:
                        lm = parsedate_to_datetime(lm).astimezone(dt.timezone.utc).isoformat()
                    except Exception:
                        pass
                row.update(last_modified=lm, sha256=sha256_bytes(content), bytes=str(len(content)))
            _append(row)
            done[filename] = row
            return row
        if str(status) in ("403", "404"):
            _append(row)
            done[filename] = row
            return row
        log.warning("%s -> %s (attempt %d)", filename, status, attempt + 1)
        time.sleep(min(300, 10 * 2 ** attempt))
    _append(row)
    done[filename] = row
    return row


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/pdf"})
    return s


def season_windows() -> list[tuple[dt.date, dt.date]]:
    """(day before first game, last game) per season, from the cached league game logs."""
    from .config import SEASONS
    from .nba_data import league_game_log

    out = []
    for s in SEASONS:
        tl = league_game_log(s)
        start = dt.date.fromisoformat(tl.GAME_DATE.min()) - dt.timedelta(days=1)
        end = dt.date.fromisoformat(tl.GAME_DATE.max())
        out.append((start, end))
    return out


def daterange(a: dt.date, b: dt.date):
    d = a
    while d <= b:
        yield d
        d += dt.timedelta(days=1)


SWITCH_PROBE = (dt.date(2025, 12, 14), dt.date(2025, 12, 31))
SWITCH_FILE = INTERIM / "format_switch.txt"


def probe_switch(session, done) -> dt.date:
    """Request both formats for every slot in the probe window; switch date = first date
    on which any 15-minute-format file exists. Hourly files continue to be requested
    for every date in the probe window, so the overlap is documented."""
    first_quarter = None
    for d in daterange(*SWITCH_PROBE):
        q_hits = 0
        for fn, st, fmt in slots_for_date(d, "hourly") + slots_for_date(d, "quarter"):
            r = fetch(session, fn, d, st, fmt, done)
            if fmt == "quarter" and r["http_status"] == "200":
                q_hits += 1
        h_hits = sum(1 for fn, st, fmt in slots_for_date(d, "hourly") if done[fn]["http_status"] == "200")
        log.info("probe %s hourly_200=%d quarter_200=%d", d, h_hits, q_hits)
        if q_hits and first_quarter is None:
            first_quarter = d
    if first_quarter is None:
        raise RuntimeError("no 15-minute-format reports found in probe window")
    SWITCH_FILE.write_text(first_quarter.isoformat())
    return first_quarter


def run(limit_dates: list[dt.date] | None = None) -> None:
    session = make_session()
    done = load_done()
    if SWITCH_FILE.exists():
        switch = dt.date.fromisoformat(SWITCH_FILE.read_text().strip())
    else:
        switch = probe_switch(session, done)
    log.info("15-minute format from %s", switch)
    dates: list[dt.date] = []
    if limit_dates:
        dates = limit_dates
    else:
        for a, b in season_windows():
            dates += list(daterange(a, b))
    n200 = 0
    for i, d in enumerate(dates):
        fmts = ["quarter"] if d >= switch else ["hourly"]
        # In the first two weeks after the switch also try hourly names (overlap check).
        if switch <= d < switch + dt.timedelta(days=14):
            fmts = ["hourly", "quarter"]
        for fmt in fmts:
            for fn, st, f in slots_for_date(d, fmt):
                r = fetch(session, fn, d, st, f, done)
                n200 += r["http_status"] == "200"
        if i % 10 == 0:
            log.info("date %s (%d/%d) cumulative 200s this run=%d", d, i + 1, len(dates), n200)
    log.info("done; %d dates", len(dates))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        # one week per season
        pil = []
        for a, b in season_windows():
            pil += list(daterange(a + dt.timedelta(days=40), a + dt.timedelta(days=46)))
        run(pil)
    else:
        run()
