"""Altair charts styled for the dark theme."""
import altair as alt
import pandas as pd

GOLD, SILVER, BRONZE, ICE = "#f5c542", "#cbd5e1", "#d08a4e", "#7dd3fc"
MEDAL_SCALE = alt.Scale(domain=["Gold", "Silver", "Bronze"], range=[GOLD, SILVER, BRONZE])
MEDAL_COLOR = alt.Color("medal:N", scale=MEDAL_SCALE, legend=alt.Legend(title=None, orient="top", labelColor="#cbd5e1"))
MEDAL_SORT = alt.EncodingSortField(field="rank", order="ascending")


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="rgba(148,163,184,.12)", domain=False, tickSize=0)
            .configure_legend(labelColor="#cbd5e1", titleColor="#cbd5e1"))


def by_sport(medal_rows: pd.DataFrame, height: int = 280) -> alt.Chart:
    counts = medal_rows.groupby(["sport", "medal", "rank"], as_index=False).size().rename(columns={"size": "count"})
    chart = alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("sport:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
        x=alt.X("count:Q", title="Medals", stack="zero"),
        color=MEDAL_COLOR, order=alt.Order("rank:Q", sort="ascending"),
        tooltip=["sport", "medal", "count"])
    return _style(chart, height)


def by_team(table: pd.DataFrame) -> alt.Chart:
    long = table.melt(id_vars=["team", "Total"], value_vars=["Gold", "Silver", "Bronze"], var_name="medal", value_name="count")
    long["rank"] = long["medal"].map({"Gold": 1, "Silver": 2, "Bronze": 3})
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("team:N", sort=alt.EncodingSortField(field="Total", order="descending", op="max"), title=None, axis=alt.Axis(labelLimit=180)),
        x=alt.X("count:Q", title="Medals", stack="zero"),
        color=MEDAL_COLOR, order=alt.Order("rank:Q", sort="ascending"), tooltip=["team", "medal", "count"])
    return _style(chart, max(220, 28 * len(table)))


def by_category(medal_rows: pd.DataFrame) -> alt.Chart:
    counts = medal_rows.groupby("category", as_index=False).size().rename(columns={"size": "count"})
    scale = alt.Scale(domain=["Boys", "Girls", "Mixed"], range=[ICE, "#f0abfc", "#a78bfa"])
    chart = alt.Chart(counts).mark_arc(innerRadius=62, outerRadius=100, cornerRadius=4).encode(
        theta="count:Q", color=alt.Color("category:N", scale=scale, legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["category", "count"])
    return _style(chart, 280)
