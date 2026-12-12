import streamlit as st

import data
import ui
from views import get_df, html

PAGE = 30


def render() -> None:
    df = get_df()
    html(ui.page_title("Athletes", "Search all medal winners by name, sport, team or medal."))

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 0.8])
    query = c1.text_input("Search by name", placeholder="🔎 e.g. Tsewang").strip().lower()
    sports = c2.multiselect("Sport", sorted(df["sport"].unique()))
    teams = c3.multiselect("State / team", sorted(df["team"].unique()))
    medal = c4.selectbox("Medal", ["Any", *data.MEDAL_ORDER])

    part = df
    if query:
        part = part[part["athlete"].str.lower().str.contains(query, regex=False)]
    if sports:
        part = part[part["sport"].isin(sports)]
    if teams:
        part = part[part["team"].isin(teams)]
    if medal != "Any":
        part = part[part["medal"] == medal]

    found = data.athletes(part)
    order = st.segmented_control("Sort by", ["Name", "Most medals"], default="Name")
    found = found.sort_values(["medals", "athlete"], ascending=[False, True]) if order == "Most medals" else found.sort_values("athlete")

    html(ui.section_title("Results", len(found)))
    if found.empty:
        html(ui.empty("No athletes match these filters. Try removing one."))
        return

    shown = st.session_state.get("shown", PAGE) if st.session_state.get("filters") == (query, tuple(sports), tuple(teams), medal, order) else PAGE
    st.session_state["filters"] = (query, tuple(sports), tuple(teams), medal, order)
    cols = st.columns(3)
    for i, r in enumerate(found.head(shown).itertuples(index=False)):
        with cols[i % 3]:
            html(ui.athlete_card(r.athlete, r.team, r.sports, r.medals, r.best_medal))

    more, download = st.columns([1, 1])
    if len(found) > shown and more.button(f"Show more ({len(found) - shown} left)", width="stretch"):
        st.session_state["shown"] = shown + PAGE
        st.rerun()
    st.session_state["shown"] = shown
    export = part[["athlete", "kid", "team", "sport", "event_label", "medal"]].rename(columns={"event_label": "event"})
    download.download_button("Download these results (CSV)", export.to_csv(index=False), "kiwg2024_athletes.csv", "text/csv", width="stretch")
