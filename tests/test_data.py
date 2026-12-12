import pandas as pd
import pytest

import data


@pytest.fixture(scope="module")
def df():
    return data.load()


def test_team_spellings_are_merged(df):
    assert "ARMY" not in set(df["team"])
    assert "Army" in set(df["team"])


def test_event_typos_are_fixed(df):
    events = " ".join(df["event"])
    assert "Trach" not in events
    assert "mtr" not in events


def test_names_are_tidy(df):
    assert df["athlete"].str.contains("  ").sum() == 0
    assert (df["athlete"] == df["athlete"].str.strip()).all()
    assert "Eklavya Jagal" in set(df["athlete"])


def test_team_medals_count_once(df):
    m = data.medals(df)
    assert len(m) == 126
    assert m["medal"].value_counts().to_dict() == {"Gold": 42, "Silver": 42, "Bronze": 42}
    hockey = m[(m["sport"] == "Ice Hockey") & (m["team"] == "Army") & (m["category"] == "Boys")]
    assert len(hockey) == 1 and hockey.iloc[0]["athletes"] > 1


def test_medal_table_order_and_totals(df):
    table = data.medal_table(df)
    assert table.iloc[0]["team"] == "Army"
    assert table.iloc[0][["Gold", "Silver", "Bronze", "Total"]].tolist() == [10, 5, 6, 21]
    assert table["Total"].sum() == 126
    assert table["Rank"].is_monotonic_increasing
    tied = table[table["team"].isin(["Telangana", "Uttar Pradesh"])]
    assert tied["Rank"].nunique() == 1  # equal medals share a rank


def test_athletes_are_unique_by_kid(df):
    people = data.athletes(df)
    assert len(people) == df["kid"].nunique() == 230
    assert people["kid"].is_unique
    assert set(people["best_medal"]) <= {"Gold", "Silver", "Bronze"}


def test_podium_lists_gold_silver_bronze(df):
    sport, event = "Alpine Ski", "Giant Slalom (Boys)"
    rows = data.podium(df, sport, event)
    assert rows["medal"].tolist() == ["Gold", "Silver", "Bronze"]


def test_clean_handles_extra_whitespace():
    raw = pd.DataFrame([{
        "S.no.": 1, "First Name": "  asha   KUMARI ", "Sport Name": "Ice  skating", "Event Name": "Speed Skating Short Trach 300mtr",
        "Certification Number": "X", "State Name": "ARMY", "Position": "FIRST", "KID.": "K1", "Category": "girls",
    }])
    row = data.clean(raw).iloc[0]
    assert row["athlete"] == "Asha Kumari"
    assert row["sport"] == "Ice Skating"
    assert row["event"] == "Speed Skating Short Track 300m"
    assert row["team"] == "Army" and row["category"] == "Girls" and row["medal"] == "Gold"
