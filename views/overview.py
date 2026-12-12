import streamlit as st

import charts
import data
import ui
from views import get_df, html


def render() -> None:
    df = get_df()
    s, m, table = data.summary(df), data.medals(df), data.medal_table(df)

    html(ui.hero("Khelo India Winter Games 2024",
                 "Every medal, athlete and team from the winter games, in one place.", "Medal explorer"))
    html(ui.kpi_row(ui.kpi(s["medals"], "Medals awarded", "🏅"), ui.kpi(s["athletes"], "Medal-winning athletes", "⛷️"),
                    ui.kpi(s["teams"], "States and teams", "🏔️"), ui.kpi(s["sports"], "Sports", "❄️"),
                    ui.kpi(s["events"], "Events", "🎿")))

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        html(ui.section_title("Medal table", s["teams"]))
        html(ui.medal_table(table))
        st.caption("Team medals count once, no matter how many players share them.")
    with right:
        html(ui.section_title("Breakdown"))
        by_sport, by_team, by_category = st.tabs(["By sport", "By team", "By category"])
        with by_sport:
            st.altair_chart(charts.by_sport(m), width="stretch", theme=None)
        with by_team:
            st.altair_chart(charts.by_team(table), width="stretch", theme=None)
        with by_category:
            st.altair_chart(charts.by_category(m), width="stretch", theme=None)
        html(ui.section_title("Highlights"))
        html("".join(ui.highlight(*h) for h in data.highlights(df)))

    multi = data.athletes(df).query("medals > 1").sort_values(["medals", "athlete"], ascending=[False, True])
    html(ui.section_title("Athletes with more than one medal", len(multi)))
    if multi.empty:
        html(ui.empty("No athlete won more than one medal."))
        return
    cols = st.columns(3)
    for i, r in enumerate(multi.head(9).itertuples(index=False)):
        with cols[i % 3]:
            html(ui.athlete_card(r.athlete, r.team, r.sports, r.medals, r.best_medal))
