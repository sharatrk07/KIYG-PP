import streamlit as st

import charts
import data
import ui
from views import get_df, html


def render() -> None:
    df = get_df()
    table = data.medal_table(df)
    html(ui.page_title("States and teams", "Pick a team to see its medals, sports and squad."))

    team = st.selectbox("State / team", table["team"].tolist())
    row = table[table["team"] == team].iloc[0]
    m = data.medals(df)
    mine = m[m["team"] == team]
    squad = df[df["team"] == team]
    share = len(mine) / len(m)

    html(ui.kpi_row(ui.kpi(f"#{row.Rank}", "Medal table rank", "🏆"), ui.kpi(row.Gold, "Gold", "🥇"),
                    ui.kpi(row.Silver, "Silver", "🥈"), ui.kpi(row.Bronze, "Bronze", "🥉"),
                    ui.kpi(f"{share:.0%}", "Share of all medals", "📊"), ui.kpi(squad["kid"].nunique(), "Medal-winning athletes", "⛷️")))

    left, right = st.columns([1, 1.1], gap="large")
    with left:
        html(ui.section_title("Medals by sport"))
        st.altair_chart(charts.by_sport(mine, height=max(140, 46 * mine['sport'].nunique())), width="stretch", theme=None)
        html(ui.section_title("Where they stand"))
        html(ui.medal_table(table, highlight=team))
    with right:
        html(ui.section_title("All medals", len(mine)))
        listing = mine.assign(Medal=mine["medal"].map(lambda x: f"{ui.MEDAL_ICON[x]} {x}"))
        listing = listing.sort_values(["rank", "sport", "event_label"])[["Medal", "sport", "event_label", "athletes"]]
        st.dataframe(listing.rename(columns={"sport": "Sport", "event_label": "Event", "athletes": "Athletes"}),
                     hide_index=True, width="stretch", height=min(560, 38 * (len(listing) + 1)))
