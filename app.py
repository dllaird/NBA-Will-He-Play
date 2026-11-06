"""NBA - Will He Play?  Live chance-to-play for today's injury reports.

Run from the repository root:
    streamlit run app.py --server.address 127.0.0.1

Shows every game of the day with both teams side by side. A player appears if his FIRST listing for the
game was Probable, Questionable or Doubtful, and stays whatever his status becomes later. G League
listings are left out.

Updates itself: a background thread checks every minute whether a new injury report has been
published (the NBA posts one every 15 minutes) and rescores as soon as one appears. Schedule, box scores
and game status are refreshed every 30 minutes. The page redraws every 30 seconds.
"""
from __future__ import annotations

import datetime as dt
import threading
import time

import pandas as pd
import streamlit as st

from willheplay.live import LIVE, day_games, new_reports, read_status, today_et, update

POLL_SECONDS = 60
FULL_REFRESH_SECONDS = 30 * 60
st.set_page_config(page_title="NBA - Will He Play?", page_icon="🏀", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_resource
def start_updater() -> threading.Thread:
    """One background thread per server process."""
    def loop():
        last_full, last_date = 0.0, None
        while True:
            d = today_et()
            try:
                if d != last_date or time.time() - last_full > FULL_REFRESH_SECONDS:
                    update(d, refresh_stats=True)
                    last_full, last_date = time.time(), d
                elif new_reports(d) > 0:
                    update(d, refresh_stats=False)
            except Exception:          # update() records its own errors; never let the thread die
                pass
            time.sleep(POLL_SECONDS)
    th = threading.Thread(target=loop, daemon=True, name="will-he-play-updater")
    th.start()
    return th


start_updater()
st.title("🏀 NBA - Will He Play?")

COLCFG = {
    "Player": st.column_config.TextColumn(width="medium"),
    "Status": st.column_config.TextColumn(width="small", help="Status on each report today, in order"),
    "Chance to play": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%", width="medium"),
    "Reason": st.column_config.TextColumn(width="large"),
}


def team_table(rows: pd.DataFrame, team: str) -> None:
    st.markdown(f"**{team}**")
    if rows.empty:
        st.caption("No one listed Probable, Questionable or Doubtful.")
        return
    v = rows.sort_values("chance", ascending=False).rename(columns={
        "player_name": "Player", "statuses": "Status", "chance": "Chance to play", "reason": "Reason"})
    st.dataframe(v[["Player", "Status", "Chance to play", "Reason"]], hide_index=True, width="stretch",
                 column_config=COLCFG, height=min(38 + 35 * len(v), 600))


@st.fragment(run_every="30s")
def board() -> None:
    date = today_et()
    s = read_status()
    fmt = lambda x: dt.datetime.fromisoformat(x).strftime("%I:%M %p").lstrip("0")
    if s.get("running"):
        st.caption("Updating…")
    elif s.get("finished"):
        if s.get("ok"):
            rep = f"Latest injury report {fmt(s['latest_report'])} ET · " if s.get("latest_report") else ""
            st.caption(f"{rep}updated {fmt(s['finished'])} ET")
        else:
            st.error(f"Last update failed at {fmt(s['finished'])} ET: {s.get('error', '')}")
    games = day_games(date)
    if games.empty:
        st.info("Loading today's schedule…" if not s.get("finished") else "No games today.")
        return
    path = LIVE / f"board_{date}.csv"
    b = pd.read_csv(path, dtype={"game_id": str}) if path.exists() and path.stat().st_size > 2 else \
        pd.DataFrame(columns=["game_id", "team_code"])
    for g in games.itertuples():
        rows = b[b.game_id == g.game_id]
        with st.container(border=True):
            st.subheader(f"{g.away} @ {g.home}")
            st.caption(f"{g.tip_et} ET · {g.game_state}")
            left, right = st.columns(2)
            with left:
                team_table(rows[rows.team_code == g.away], f"{g.away} (away)")
            with right:
                team_table(rows[rows.team_code == g.home], f"{g.home} (home)")


board()
