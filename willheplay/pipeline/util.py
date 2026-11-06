"""Shared helpers: logging, rate limiting, hashing."""
from __future__ import annotations

import hashlib
import logging
import sys
import threading
import time
from pathlib import Path

from .config import LOGS


def get_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)
        if LOGS.is_dir():                     # log files only during a rebuild (data/build/logs)
            fh = logging.FileHandler(LOGS / f"{name.split('.')[-1]}.log", encoding="utf-8")
            fh.setFormatter(fmt)
            log.addHandler(fh)
        log.propagate = False
    return log


class RateLimiter:
    """Guarantees at least `min_interval` seconds between successive calls."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delta = now - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def repair_csv_tail(p: Path) -> int:
    """Drop a partial last line left by an interrupted append (power loss / forced shutdown).
    Returns the number of bytes removed. Safe to call on every start-up."""
    if not p.exists() or p.stat().st_size == 0:
        return 0
    with p.open("rb+") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 1))
        if f.read(1) == b"\n":
            return 0
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n") + 1
        f.truncate(cut)
        return size - cut


def atomic_write_bytes(p: Path, content: bytes) -> None:
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(content)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(p)
