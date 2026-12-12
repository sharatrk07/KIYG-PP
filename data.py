"""Load and clean the Khelo India Winter Games 2024 medal list.

The source file has one row per athlete. In team events (such as ice hockey) every player of
the team has a row, so counting rows would overstate the medals. A medal here is one
unique combination of sport, event, category, team and position.
"""
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "kiwg2024_medals.csv"
MEDALS = {"FIRST": ("Gold", 1), "SECOND": ("Silver", 2), "THIRD": ("Bronze", 3)}
MEDAL_ORDER = ["Gold", "Silver", "Bronze"]
SERVICES = {"Army", "ITBP"}  # service teams, as opposed to states and union territories

EVENT_FIXES = {"Trach": "Track", "mtr": "m"}  # typos and mixed units in the source file


def _clean_event(name: str) -> str:
    for wrong, right in EVENT_FIXES.items():
        name = name.replace(wrong, right)
    return name


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one tidy row per athlete and medal, with readable column names."""
    df = raw.rename(columns={
        "First Name": "athlete", "Sport Name": "sport", "Event Name": "event", "State Name": "team",
        "Category": "category", "Position": "position", "KID.": "kid", "Certification Number": "certificate",
    })[["athlete", "kid", "sport", "event", "category", "team", "position", "certificate"]].copy()

    for col in df.columns:  # trim and collapse repeated spaces
        df[col] = df[col].astype(str).str.split().str.join(" ")

    df["athlete"] = df["athlete"].str.title()
    df["sport"] = df["sport"].str.title()
    df["event"] = df["event"].map(_clean_event)
    df["team"] = df["team"].replace({"ARMY": "Army"})
    df["category"] = df["category"].str.title()
    df["medal"] = df["position"].map(lambda p: MEDALS[p][0])
    df["rank"] = df["position"].map(lambda p: MEDALS[p][1])
    df["team_type"] = df["team"].map(lambda t: "Services" if t in SERVICES else "State / UT")
    df["event_label"] = df["event"] + " (" + df["category"] + ")"
    return df.drop(columns="position")


def load() -> pd.DataFrame:
    return clean(pd.read_csv(DATA_FILE, sep=";"))


def medals(df: pd.DataFrame) -> pd.DataFrame:
    """One row per medal won, with the number of athletes who share it."""
    keys = ["sport", "event", "event_label", "category", "team", "team_type", "medal", "rank"]
    out = df.groupby(keys, as_index=False).agg(athletes=("kid", "nunique"))
    out["is_team_medal"] = out["athletes"] > 1
    return out.sort_values(["sport", "event_label", "rank"]).reset_index(drop=True)


def medal_table(df: pd.DataFrame) -> pd.DataFrame:
    """Medal table by team, ranked by gold, then silver, then bronze."""
    counts = medals(df).pivot_table(index="team", columns="medal", values="rank", aggfunc="count", fill_value=0)
    table = counts.reindex(columns=MEDAL_ORDER, fill_value=0).reset_index()
    table["Total"] = table[MEDAL_ORDER].sum(axis=1)
    table = table.sort_values(MEDAL_ORDER + ["team"], ascending=[False, False, False, True]).reset_index(drop=True)
    table.insert(0, "Rank", table[MEDAL_ORDER].apply(tuple, axis=1).rank(method="min", ascending=False).astype(int))
    return table


def athletes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per athlete (by KID) with the sports and medals they won."""
    grouped = df.groupby("kid")
    out = grouped.agg(
        athlete=("athlete", "first"), team=("team", "first"), medals=("medal", "count"),
        best=("rank", "min"), sports=("sport", lambda s: ", ".join(sorted(set(s)))),
    ).reset_index()
    out["best_medal"] = out["best"].map({1: "Gold", 2: "Silver", 3: "Bronze"})
    return out.drop(columns="best")


def podium(df: pd.DataFrame, sport: str, event_label: str) -> pd.DataFrame:
    """Medals of one event with the athletes behind each, ordered gold to bronze."""
    part = df[(df["sport"] == sport) & (df["event_label"] == event_label)]
    return (part.groupby(["rank", "medal", "team"])["athlete"].apply(lambda s: sorted(set(s)))
            .reset_index().sort_values(["rank", "team"]).reset_index(drop=True))


def summary(df: pd.DataFrame) -> dict:
    m = medals(df)
    return {
        "medals": len(m), "athletes": df["kid"].nunique(), "teams": df["team"].nunique(),
        "sports": df["sport"].nunique(), "events": df["event_label"].nunique(),
        "gold": int((m["medal"] == "Gold").sum()), "silver": int((m["medal"] == "Silver").sum()),
        "bronze": int((m["medal"] == "Bronze").sum()),
    }


def highlights(df: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Short facts for the overview as (icon, label, value, detail)."""
    table, m, people = medal_table(df), medals(df), athletes(df)
    most_gold = table.sort_values(["Gold", "Total"], ascending=False).iloc[0]
    most_total = table.sort_values(["Total", "Gold"], ascending=False).iloc[0]
    sport = m["sport"].value_counts()
    top = people["medals"].max()
    leaders = people[people["medals"] == top].sort_values("athlete")
    leader = leaders.iloc[0]["athlete"] + (f" and {len(leaders) - 1} more" if len(leaders) > 1 else "")
    girls = (m["category"] == "Girls").sum()
    return [
        ("🥇", "Most gold medals", most_gold["team"], f"{most_gold['Gold']} gold"),
        ("🏅", "Most medals overall", most_total["team"], f"{most_total['Total']} medals"),
        ("🎿", "Busiest sport", sport.index[0], f"{sport.iloc[0]} medals"),
        ("⭐", "Most medals by one athlete", leader, f"{top} medals"),
        ("👩", "Medals in girls' events", f"{girls / len(m):.0%} of all medals", f"{girls} medals"),
    ]
