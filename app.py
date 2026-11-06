"""NBA - Will He Play?  Live chance-to-play for every player on today's injury reports.

Run from the repository root:
    streamlit run app.py --server.address 127.0.0.1

While the app is open it refreshes the data every UPDATE_MINUTES (default 15): it fetches the newest
injury reports, scores every listed player with the compact model (models/will_he_play_glm.json) and
redraws. Every game of the day is shown, with the two teams side by side.
"""
from __future__ import annotations

import datetime as dt
import os
import threading
import time

import pandas as pd
import streamlit as st

from willheplay.live import ET, LIVE, day_games, read_status, today_et, update

UPDATE_MINUTES = float(os.environ.get("UPDATE_MINUTES", "15"))
st.set_page_config(page_title="NBA - Will He Play?", page_icon="🏀", layout="wide")


@st.cache_resource
def start_updater() -> threading.Thread:
    """One background thread per server process: refresh today's board every UPDATE_MINUTES."""
    def loop():
        while True:
            update(today_et())
            time.sleep(60 * UPDATE_MINUTES)
    th = threading.Thread(target=loop, daemon=True, name="will-he-play-updater")
    th.start()
    return th


start_updater()

with st.sidebar:
    day = st.date_input("Game date (ET)", value=dt.date.fromisoformat(today_et()))
    date = day.isoformat()
    if st.button("Update now", width="stretch"):
        with st.spinner("Fetching reports and scoring…"):
            update(date)
    st.caption(f"Today's games refresh every {UPDATE_MINUTES:g} min while the app is open.")
    st.divider()
    st.markdown(
        "**Chance to play**\n"
        "- Questionable / Probable / Doubtful: the Will-He-Play model\n"
        "- Out: **0%**\n"
        "- Available, or dropped from the report: **100%**\n"
        "- After the game: played **100%**, did not play **0%**\n"
        "- Non-injury reasons (G League, personal): the historical play rate for that status")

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
        st.caption("No players on the injury report.")
        return
    v = rows.sort_values("chance", ascending=False).rename(columns={
        "player_name": "Player", "statuses": "Status", "chance": "Chance to play", "reason_raw": "Reason"})
    st.dataframe(v[["Player", "Status", "Chance to play", "Reason"]], hide_index=True, width="stretch",
                 column_config=COLCFG, height=min(38 + 35 * len(v), 600))


@st.fragment(run_every="60s")
def board(date: str) -> None:
    s = read_status()
    if s.get("running"):
        st.info("Updating…")
    elif s.get("finished"):
        fin = dt.datetime.fromisoformat(s["finished"]).strftime("%b %d, %I:%M %p").replace(" 0", " ")
        if s.get("ok"):
            st.caption(f"Last update {fin} ET")
        else:
            st.error(f"Last update failed ({fin} ET): {s.get('error', '')}")
    games = day_games(date)
    path = LIVE / f"board_{date}.csv"
    b = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=["game_id"])
    if games.empty:
        st.info("No schedule loaded for this date yet. Press **Update now**." if not path.exists()
                else "No games on this date.")
        return
    for g in games.itertuples():
        rows = b[b.game_id == g.game_id]
        with st.container(border=True):
            asof = f" · report as of {rows.as_of.iloc[0]} ET" if len(rows) else ""
            st.subheader(f"{g.away} @ {g.home}")
            st.caption(f"{g.tip_et} ET · {g.game_state}{asof}")
            left, right = st.columns(2)
            with left:
                team_table(rows[rows.team_code == g.away], f"{g.away} (away)")
            with right:
                team_table(rows[rows.team_code == g.home], f"{g.home} (home)")


board(date)
