import streamlit as st

import data
import ui
from views import get_df, html


def render() -> None:
    df = get_df()
    html(ui.page_title("Events", "See who stood on the podium in every event."))

    c1, c2 = st.columns(2)
    sport = c1.selectbox("Sport", sorted(df["sport"].unique()))
    events = sorted(df.loc[df["sport"] == sport, "event_label"].unique())
    event = c2.selectbox("Event", events)

    rows = data.podium(df, sport, event)
    html(ui.section_title(event))
    html(ui.podium(rows))

    team_rows = [r for r in rows.itertuples(index=False) if len(r.athlete) > 1]
    for r in team_rows:
        with st.expander(f"{r.medal} · {r.team} squad ({len(r.athlete)} athletes)"):
            html('<div class="chips">' + "".join(ui.chip(n) for n in r.athlete) + "</div>")

    others = len(events) - 1
    st.caption(f"{sport} has {others} other event{'s' if others != 1 else ''} in the results.")
