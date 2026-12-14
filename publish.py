"""Will He Play? - publish the board as a static site (run by .github/workflows/site.yml).

    python publish.py site                 score today's board once and write site/board.json
    python publish.py site --watch 320     then keep going for up to 320 minutes: wait for each 15-minute injury
                                           report, rescore and write the file again
    add --push                             push the folder to the gh-pages branch after every write

`site` must already hold the built page: web/dist, built with VITE_BOARD_URL=board.json so the page reads that file
instead of asking server.py. board.json is the same JSON server.py serves at /api/board. With --push the folder must
also be a git repository whose `origin` is the GitHub repository; each push replaces the gh-pages branch with one
commit, which GitHub Pages serves.

--watch stops early when every game of the day is final, or there are none: the workflow's next scheduled run takes
over, so between game days all that runs is one short update every half hour.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

from server import next_slot
from willheplay.live import ET, read_board, read_status, today_et, update, wait_for_report


def log(*a) -> None:
    print(dt.datetime.now(ET).strftime("%I:%M:%S %p"), *a, flush=True)


def write(site: Path) -> dict:
    """Update the board and write site/board.json. Returns what was written."""
    date = today_et()
    update(date, refresh_stats=True)                  # records its own errors in the status
    body = {"board": read_board(date), "status": read_status(), "today": date}
    tmp = site / "board.json.tmp"
    tmp.write_text(json.dumps(body, default=str), encoding="utf-8")
    tmp.replace(site / "board.json")
    (site / ".nojekyll").touch()                      # tells GitHub Pages to serve the files as they are
    s, games = body["status"], body["board"]["games"]
    log(f"board {date}: {len(games)} games, {s.get('players', 0)} players, report {s.get('latest_report') or 'none'}, "
        f"{s.get('seconds')}s" if s.get("ok") else f"update failed: {s.get('error')}")
    return body


def push(site: Path) -> None:
    """Replace the gh-pages branch with the folder as a single commit (the branch keeps no history)."""
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(site), *a], check=True, capture_output=True, text=True).stdout.strip()
    try:
        git("add", "-A")
        commit = git("commit-tree", git("write-tree"), "-m", f"Board {dt.datetime.now(ET):%Y-%m-%d %I:%M %p} ET")
        git("push", "--force", "--quiet", "origin", f"{commit}:refs/heads/gh-pages")
        log("pushed", commit[:7])
    except subprocess.CalledProcessError as e:        # the next report pushes again
        log("push failed:", (e.stderr or "").strip()[-300:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path, help="folder holding the built page")
    ap.add_argument("--watch", type=float, default=0, metavar="MINUTES", help="keep updating for this long")
    ap.add_argument("--push", action="store_true", help="push the folder to the gh-pages branch after every update")
    a = ap.parse_args()
    if not (a.site / "index.html").is_file():
        sys.exit(f"{a.site}/index.html is missing: build the page and copy web/dist there first")
    stop = dt.datetime.now(ET) + dt.timedelta(minutes=a.watch)
    slot = next_slot(dt.datetime.now(ET))             # fixed before updating, so a slow update can't skip a report
    while True:
        body = write(a.site)
        if a.push:
            push(a.site)
        now = dt.datetime.now(ET)
        if slot + dt.timedelta(minutes=15) <= now:    # fell more than a report behind: jump to the current one
            slot = next_slot(now) - dt.timedelta(minutes=15)
        if slot >= stop:
            break
        if all(g["state"] == "final" for g in body["board"]["games"]):
            log("no games left today: stopping until the next scheduled run")
            break
        time.sleep(max(0.0, (slot - now).total_seconds()))
        found = wait_for_report(slot, until=slot + dt.timedelta(minutes=15) - dt.timedelta(seconds=5))
        log(f"{slot:%I:%M %p} report {'published' if found else 'never published'}")
        slot += dt.timedelta(minutes=15)
    sys.exit(0 if body["status"].get("ok") else 1)


if __name__ == "__main__":
    main()
