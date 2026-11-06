"""Coordinate-based parser for official NBA injury-report PDFs.

Approach (no plain-text regex over whole lines):
1. pdfplumber words with x_tolerance=1 (the 2023-24+ PDFs have no space glyphs; a
   tight tolerance recovers word breaks from glyph gaps).
2. Column boundaries are rebuilt per page from the header row (Game Date, Game Time,
   Matchup, Team, Player Name, Current Status, Reason).
3. Each body word is assigned to a column; words in a column are merged into lines
   (same `top`), and consecutive lines in a column are merged into *blocks* when the
   vertical gap is below the within-cell line pitch (wrapped names / reasons).
4. Row anchors are the Current Status cells (one per player row) and NOT YET
   SUBMITTED cells (one per team row). Every other block is attached to the nearest
   anchor (distance = min(|anchor-top - block-top|, |anchor-top - block-centre|)),
   which handles both top-aligned (2021-23) and vertically centred (2023-24+) cells.
5. Grouped columns (date, time, matchup, team) are forward-filled across rows and
   pages in reading order.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

STATUSES = {"out": "Out", "doubtful": "Doubtful", "questionable": "Questionable",
            "probable": "Probable", "available": "Available"}
COLS = ["game_date", "game_time", "matchup", "team", "player", "status", "reason"]
HEADER_LABELS = {"gamedate": "game_date", "gametime": "game_time", "matchup": "matchup", "team": "team",
                 "playername": "player", "currentstatus": "status", "reason": "reason"}
NYS_KEY = "notyetsubmitted"


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@dataclass
class Line:
    col: str
    top: float
    bottom: float
    text: str


@dataclass
class Block:
    col: str
    top: float
    bottom: float
    lines: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return join_wrapped([l.text for l in self.lines])

    @property
    def center(self) -> float:
        return (self.top + self.bottom) / 2


def join_wrapped(parts: list[str]) -> str:
    out = ""
    for p in parts:
        p = p.strip()
        if not out:
            out = p
        elif out.endswith("-") and not out.endswith(" -"):
            # e.g. "Non-" + "displaced Fracture": keep hyphen, no space
            out = out + p
        else:
            out = out + " " + p
    return re.sub(r"\s+", " ", out).strip()


def _find_header(words):
    """Return (header_top, header_bottom, {col: x0}) or None."""
    cands = [w for w in words if _key(w["text"]).startswith("game") and w["top"] < 200]
    for c in sorted(cands, key=lambda w: w["top"]):
        row = sorted([w for w in words if abs(w["top"] - c["top"]) < 3], key=lambda w: w["x0"])
        cols, acc, x0 = {}, "", None
        for w in row:
            if not acc:
                x0 = w["x0"]
            acc += _key(w["text"])
            if acc in HEADER_LABELS:
                cols[HEADER_LABELS[acc]] = x0
                acc = ""
        if len(cols) == 7:
            return c["top"], max(w["bottom"] for w in row), cols
    return None


def _assign_col(x0: float, colx: dict) -> str:
    best = None
    for c, x in sorted(colx.items(), key=lambda kv: kv[1]):
        if x0 >= x - 4:
            best = c
    return best or "game_date"


def page_blocks(page, prev_colx=None):
    words = page.extract_words(x_tolerance=1, y_tolerance=2, keep_blank_chars=False)
    hdr = _find_header(words)
    if hdr is None:
        if prev_colx is None:
            return None, [], []
        # continuation page without a header row (2023-24+ layout): body starts below
        # the "Injury Report:" title line
        title = [w for w in words if _key(w["text"]).startswith("injury") and w["top"] < 80]
        hbot = max([w["bottom"] for w in words if title and abs(w["top"] - title[0]["top"]) < 3] + [0])
        colx = prev_colx
    else:
        htop, hbot, colx = hdr
    footer_top = min([w["top"] for w in words if _key(w["text"]).startswith("page") and w["top"] > hbot]
                     + [page.height])
    body = [w for w in words if w["top"] > hbot + 1 and w["top"] < footer_top - 1]
    # lines per column
    bycol: dict[str, list] = {c: [] for c in COLS}
    for w in body:
        bycol[_assign_col(w["x0"], colx)].append(w)
    lines: list[Line] = []
    for c, ws in bycol.items():
        ws.sort(key=lambda w: (round(w["top"]), w["x0"]))
        cur = []
        for w in ws:
            if cur and abs(w["top"] - cur[0]["top"]) > 2:
                lines.append(_mkline(c, cur))
                cur = []
            cur.append(w)
        if cur:
            lines.append(_mkline(c, cur))
    rx = colx["reason"]
    rules = sorted({round(e["top"], 1) for e in page.edges
                    if e["orientation"] == "h" and e["x0"] <= rx + 5 and e["x1"] >= rx + 30
                    and hbot - 2 < e["top"] < footer_top})
    dedup = []
    for y in rules:
        if not dedup or y - dedup[-1] > 1.5:
            dedup.append(y)
    return colx, lines, dedup


def _mkline(c, ws):
    ws = sorted(ws, key=lambda w: w["x0"])
    return Line(c, min(w["top"] for w in ws), max(w["bottom"] for w in ws), " ".join(w["text"] for w in ws))


def _line_pitch(lines: list[Line]) -> float:
    hs = sorted(l.bottom - l.top for l in lines)
    return hs[len(hs) // 2] if hs else 10.0


def build_blocks(lines: list[Line], anchors_tops: list[float], rules: list[float] | None = None) -> list[Block]:
    """Merge consecutive lines of a column into blocks (wrapped cells).

    Lines are merged if the gap between them (next.top - prev.bottom) is smaller than
    0.6 x text height, AND they are not both at an anchor row (two anchors = two rows)."""
    h = _line_pitch(lines)
    blocks: list[Block] = []
    for col in COLS:
        ls = sorted([l for l in lines if l.col == col], key=lambda l: l.top)
        cur: Block | None = None
        for l in ls:
            crosses_rule = bool(rules) and cur is not None and any(cur.bottom - 1 < y < l.top + 1 for y in rules)
            if cur is not None and (l.top - cur.bottom) < 0.6 * h and col in ("player", "reason", "team")                     and not crosses_rule:
                # do not merge two lines that each sit exactly on a distinct anchor row
                on_anchor_prev = any(abs(cur.lines[-1].top - a) < 1.5 for a in anchors_tops)
                on_anchor_cur = any(abs(l.top - a) < 1.5 for a in anchors_tops)
                if not (on_anchor_prev and on_anchor_cur):
                    cur.lines.append(l)
                    cur.bottom = l.bottom
                    continue
            cur = Block(col, l.top, l.bottom, [l])
            blocks.append(cur)
    return blocks


def _band_fn(rules: list[float]):
    import bisect

    def band(y: float) -> int:
        return bisect.bisect_right(rules, y)
    return band


@dataclass
class Row:
    page: int
    top: float
    game_date: str | None = None
    game_time: str | None = None
    matchup: str | None = None
    team: str | None = None
    player: str | None = None
    status: str | None = None
    reason: str | None = None
    not_yet_submitted: bool = False


def parse_pdf(path: Path) -> tuple[dict, list[dict]]:
    """Return (report_meta, rows). report_meta includes the header timestamp and warnings."""
    meta = {"header_time": None, "n_pages": 0, "warnings": []}
    rows: list[Row] = []
    prev_colx = None
    with pdfplumber.open(path) as pdf:
        meta["n_pages"] = len(pdf.pages)
        for pi, page in enumerate(pdf.pages):
            if pi == 0:
                txt = page.extract_text(x_tolerance=1) or ""
                m = re.search(r"Injury\s*Report:\s*(\d{2}/\d{2}/\d{2})\s*(\d{2}:\d{2})\s*([AP]M)", txt)
                if m:
                    meta["header_time"] = dt.datetime.strptime(" ".join(m.groups()), "%m/%d/%y %I:%M %p").isoformat()
            colx, lines, rules = page_blocks(page, prev_colx)
            if colx is not None:
                prev_colx = colx
            if colx is None:
                if page.extract_words():
                    meta["warnings"].append(f"p{pi + 1}: header not found")
                continue
            # anchors
            anchors: list[Row] = []
            for l in lines:
                if l.col == "status":
                    k = _key(l.text)
                    if k in STATUSES:
                        anchors.append(Row(pi + 1, l.top, status=STATUSES[k]))
                    else:
                        meta["warnings"].append(f"p{pi + 1}: unknown status '{l.text}'")
                elif l.col == "reason" and _key(l.text) == NYS_KEY:
                    anchors.append(Row(pi + 1, l.top, not_yet_submitted=True, reason="NOT YET SUBMITTED"))
            # NYS can also sit in the player/status columns in some layouts
            for l in lines:
                if l.col in ("player", "status") and _key(l.text) == NYS_KEY:
                    anchors.append(Row(pi + 1, l.top, not_yet_submitted=True, reason="NOT YET SUBMITTED"))
            anchors.sort(key=lambda r: r.top)
            atops = [a.top for a in anchors]
            blocks = build_blocks([l for l in lines if not (l.col in ("status",) or
                                                             (l.col in ("reason", "player") and _key(l.text) == NYS_KEY))],
                                  atops, rules)
            # carry-over: wrapped player/reason text continuing from the previous page's last row.
            # With ruled rows, a player/reason block in a band that contains no anchor and lies above
            # the page's first anchor is a carry-over. Without rules, fall back to the distance rule.
            carry = []
            band_of = _band_fn(rules)
            if pi > 0 and rows:
                first_top = anchors[0].top if anchors else float("inf")
                anchor_bands = {band_of(a.top + 3) for a in anchors}
                for col in ("player", "reason"):
                    cb = sorted([b for b in blocks if b.col == col and b.bottom < first_top + 1], key=lambda b: b.top)
                    if not cb:
                        continue
                    if not anchors:
                        carry += cb
                        continue
                    if rules:
                        carry += [b for b in cb if band_of(b.center) not in anchor_bands]
                        continue
                    near = [b for b in cb if min(abs(first_top - b.top), abs(first_top - b.center)) <= 40]
                    far = [b for b in cb if b not in near]
                    if len(near) > 1:
                        far += near[:-1]
                    carry += far
            for b in carry:
                blocks.remove(b)
                prev_row = rows[-1]
                attr = b.col
                setattr(prev_row, attr, join_wrapped([getattr(prev_row, attr) or "", b.text]))
                meta.setdefault("carryovers", 0)
                meta["carryovers"] += 1
            if not anchors:
                if blocks:
                    meta["warnings"].append(f"p{pi + 1}: {len(blocks)} blocks but no anchors")
                continue
            for b in blocks:
                dist = [min(abs(a.top - b.top), abs(a.top - b.center)) for a in anchors]
                if rules and b.col in ("player", "reason"):
                    bb = band_of(b.center)
                    same = [i for i, a in enumerate(anchors) if band_of(a.top + 3) == bb]
                    if len(same) == 1:
                        dist = [0 if i == same[0] else 1e9 for i in range(len(anchors))]
                if b.col in ("game_date", "game_time", "matchup", "team"):
                    # group labels: attach to the nearest anchor at/below the block top
                    # (allow small tolerance for centred rows)
                    dist = [d if a.top >= b.top - 25 else 1e9 for d, a in zip(dist, anchors)]
                j = min(range(len(anchors)), key=lambda i: dist[i])
                a = anchors[j]
                if dist[j] > 40:
                    meta["warnings"].append(f"p{pi + 1}: orphan {b.col} block '{b.text}' at {b.top:.0f}")
                    continue
                attr = b.col
                prev = getattr(a, attr)
                if prev and attr in ("player", "reason"):
                    # two blocks for the same anchor: order by top
                    setattr(a, attr, join_wrapped([prev, b.text]))
                elif prev:
                    meta["warnings"].append(f"p{pi + 1}: duplicate {attr} for anchor at {a.top:.0f}")
                else:
                    setattr(a, attr, b.text)
            rows.extend(anchors)
    # forward fill grouped columns in reading order
    out = []
    ff = {"game_date": None, "game_time": None, "matchup": None, "team": None}
    for r in rows:
        if r.game_date:
            ff.update(game_date=r.game_date)
        if r.game_time:
            ff.update(game_time=r.game_time)
        if r.matchup:
            ff.update(matchup=r.matchup, team=None)
        if r.team:
            ff.update(team=r.team)
        d = {"page": r.page, "row_top": round(r.top, 1),
             "game_date": ff["game_date"], "game_time": ff["game_time"], "matchup": ff["matchup"],
             "team": ff["team"], "player_name_raw": r.player, "status": r.status, "reason_raw": r.reason,
             "team_not_yet_submitted": r.not_yet_submitted,
             "group_label_on_row": bool(r.team or r.matchup)}
        out.append(d)
        if not r.not_yet_submitted and not r.player:
            meta["warnings"].append(f"p{r.page}: status row without player at {r.top:.0f}")
    return meta, out


if __name__ == "__main__":
    import sys

    import pandas as pd

    meta, rows = parse_pdf(Path(sys.argv[1]))
    print(meta)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60, "display.max_rows", 500)
    print(pd.DataFrame(rows).drop(columns=["row_top"]))
