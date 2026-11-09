"""Parse every downloaded PDF (multiprocessing) into data/interim/listings_raw.parquet.

Cached per PDF (data/interim/parsed/<sha256>.parquet) so re-runs only parse new files.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pandas as pd

from .config import INTERIM, RAW_REPORTS
from .util import get_logger

log = get_logger("willheplay.parse_all")
PARSER_VERSION = 3  # bump to invalidate the per-PDF parse cache
PARSED = INTERIM / "parsed"


def _one(args):
    fn, sha = args
    out = PARSED / f"{sha}_v{PARSER_VERSION}.parquet"
    mout = PARSED / f"{sha}_v{PARSER_VERSION}.json"
    if out.exists() and mout.exists():
        return fn, sha, None
    from .parse_reports import parse_pdf

    try:
        meta, rows = parse_pdf(RAW_REPORTS / fn)
    except Exception as e:  # corrupt PDF
        meta, rows = {"header_time": None, "n_pages": 0, "warnings": [f"parse error: {e!r}"]}, []
    df = pd.DataFrame(rows, columns=["page", "row_top", "game_date", "game_time", "matchup", "team",
                                     "player_name_raw", "status", "reason_raw", "team_not_yet_submitted",
                                     "group_label_on_row"])
    # parquet first, then the .json marker; both via tmp+rename so a shutdown never leaves
    # a truncated cache entry that later passes would trust
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    mtmp = mout.with_name(mout.name + ".tmp")
    mtmp.write_text(json.dumps(meta))
    mtmp.replace(mout)
    return fn, sha, None


def run(workers: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    PARSED.mkdir(parents=True, exist_ok=True)
    log_df = pd.read_csv(INTERIM / "reports_log.csv", dtype=str)
    ok = log_df[log_df.http_status == "200"].drop_duplicates("filename", keep="last")
    tasks = list(zip(ok.filename, ok.sha256))
    todo = [t for t in tasks if not (PARSED / f"{t[1]}_v{PARSER_VERSION}.json").exists()]
    log.info("%d PDFs, %d not parsed yet", len(tasks), len(todo))
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, _ in enumerate(ex.map(_one, todo, chunksize=8)):
                if i % 2000 == 0:
                    log.info("parsed %d/%d", i, len(todo))
    except BrokenProcessPool:  # a worker died (seen on locked-down Windows machines): finish in this process
        log.warning("process pool failed; parsing the rest one at a time")
        for t in todo:
            _one(t)
    frames, metas = [], []
    for fn, sha in tasks:
        d = pd.read_parquet(PARSED / f"{sha}_v{PARSER_VERSION}.parquet")
        d.insert(0, "report_id", fn)
        frames.append(d)
        m = json.loads((PARSED / f"{sha}_v{PARSER_VERSION}.json").read_text())
        metas.append({"report_id": fn, "header_time": m["header_time"], "n_pages": m["n_pages"],
                      "n_warnings": len(m["warnings"]), "warnings": " | ".join(m["warnings"])[:2000],
                      "n_rows": len(d)})
    allrows = pd.concat(frames, ignore_index=True)
    meta = pd.DataFrame(metas)
    allrows.to_parquet(INTERIM / "listings_raw.parquet", index=False)
    meta.to_csv(INTERIM / "parse_meta.csv", index=False)
    log.info("rows=%d reports=%d reports_with_warnings=%d", len(allrows), len(meta), (meta.n_warnings > 0).sum())
    return allrows, meta


if __name__ == "__main__":
    run()
