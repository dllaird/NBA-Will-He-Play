"""Will He Play? - local web app.

    python server.py                 then open http://127.0.0.1:8501
    python server.py --model glm     score with another model (see willheplay/model.py)

Serves the React page (built into web/dist by `npm install && npm run build`) and the board as JSON (/api/board). A background thread keeps the board current:
the NBA publishes an injury report every 15 minutes, and at each slot the thread checks once a second until the
new report appears, then rescores (see updater()). The page picks up a new board within a few seconds.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from willheplay import model
from willheplay.live import ET, read_board, read_status, today_et, update, wait_for_report

WEB = Path(__file__).resolve().parent / "web" / "dist"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}  # Windows' registry can map .js to text/plain


def next_slot(now: dt.datetime) -> dt.datetime:
    """The next quarter hour after `now` (reports are published every 15 minutes: :00, :15, :30, :45)."""
    return now.replace(second=0, microsecond=0) + dt.timedelta(minutes=15 - now.minute % 15)


def updater() -> None:
    """Full update now, then once per report slot: at 4:30 PM, say, ask for the 4:30 report once a second until it
    is published (usually within seconds), then rescore everything (reports, schedule, game status, box scores).
    A slot whose report never appears is given up when the next slot starts, and the board is refreshed anyway."""
    slot = next_slot(dt.datetime.now(ET))         # fixed before updating, so a slow update can't skip a slot
    while True:
        try:
            update(today_et(), refresh_stats=True)
        except Exception:          # update() records its own errors; never let the thread die
            pass
        now = dt.datetime.now(ET)
        if slot + dt.timedelta(minutes=15) <= now:    # fell more than a slot behind: jump to the current one
            slot = next_slot(now) - dt.timedelta(minutes=15)
        time.sleep(max(0.0, (slot - now).total_seconds()))
        try:
            found = wait_for_report(slot, until=slot + dt.timedelta(minutes=15) - dt.timedelta(seconds=5))
            print(f"{slot:%I:%M %p} report {'published' if found else 'never published'} "
                  f"({dt.datetime.now(ET):%I:%M:%S %p}); rescoring", flush=True)
        except Exception:
            pass
        slot += dt.timedelta(minutes=15)


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/board":
            date = parse_qs(url.query).get("date", [today_et()])[0]
            body = {"board": read_board(date), "status": read_status(), "today": today_et()}
            return self._send(json.dumps(body, default=str).encode(), "application/json")
        name = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
        f = (WEB / name).resolve()
        if WEB not in f.parents or not f.is_file():
            return self._send(b"not found", "text/plain", 404)
        ctype = TYPES.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self._send(f.read_bytes(), ctype)

    def log_message(self, *args) -> None:  # quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--model", choices=list(model.ARCHS), default=model.DEFAULT, help="which fitted model scores the board")
    ap.add_argument("--no-update", action="store_true", help="serve the last saved board without fetching")
    a = ap.parse_args()
    model.use(a.model)
    if not a.no_update:
        threading.Thread(target=updater, daemon=True, name="will-he-play-updater").start()
    if not (WEB / "index.html").is_file():
        print("web/dist is missing: run `npm install && npm run build` first (or `npm run dev` for live editing)")
    print(f"Will He Play? ({a.model} model) -> http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
