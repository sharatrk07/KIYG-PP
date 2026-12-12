# Khelo India Winter Games 2024: Medal Explorer

An interactive dashboard for the medal list of the Khelo India Winter Games 2024. Look up any medal winner, see who stood on the podium in every event, and compare states and teams.

**Live app:** https://khelo-india-winter-games-2024.streamlit.app

![Overview](docs/overview.jpg)

## Features

- **Overview dashboard.** Headline numbers, a ranked medal table, and charts by sport, team and category, plus quick highlights such as the busiest sport and the most decorated athletes.
- **Athlete search.** Search by name and filter by sport, state or team, and medal. Sort by name or by number of medals, and download the results as CSV.
- **Event podiums.** Pick a sport and an event to see the gold, silver and bronze winners. Team events show the full squad.
- **Team profiles.** Medal rank, share of all medals, a chart by sport, the full list of medals, and the team's position in the medal table.
- **Correct medal counts.** In team events every player has a row in the source data. The app counts a team medal once, so ice hockey does not inflate the table.
- **Cleaned data.** Duplicate team spellings (`ARMY` and `Army`), event-name typos and inconsistent name casing are fixed when the data loads.
- **Responsive dark theme.** Custom CSS with a winter look that also works on phones.

| Athletes | Teams |
|---|---|
| ![Athletes](docs/athletes.jpg) | ![Teams](docs/teams.jpg) |

## Project structure

```
app.py                  Entry point and top navigation
views/                  One module per page: overview, athletes, events, teams
data.py                 Loading, cleaning and medal calculations (no Streamlit code)
charts.py               Altair charts styled for the dark theme
ui.py                   HTML components such as the medal table, cards and podium
styles.css              Theme and layout
data/                   Medal list as CSV
notebooks/              The original prediction experiment
tests/                  Tests for the data logic, run by GitHub Actions
```

## Run locally

```bash
git clone https://github.com/sharatrk07/KIYG-PP.git
cd KIYG-PP
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `pip install pytest && pytest`.

## Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and create an app from this repository.
2. Set the main file to `app.py`. No secrets are needed.
3. Under **Settings → Sharing**, make the app public.

## The prediction experiment

This project started as a model that predicted a medal position from the sport, event, state and category. The notebook [`notebooks/medal_prediction.ipynb`](notebooks/medal_prediction.ipynb) compares four models, and it shows why the app no longer uses one.

| Test | Accuracy |
|---|---:|
| Random train/test split | 74% |
| Whole teams held out of training | 21% |
| Always guessing the most common position | 37% |

The file only lists medal winners, and team members share identical features, so a random split leaks the answer through teammates. When teams are held out, accuracy falls below guessing. Predicting winners would need results for all participants, not only the medallists, so the app shows real results instead.

To run the notebook: `pip install -r notebooks/requirements.txt`.

## Data

The medal list of the Khelo India Winter Games 2024 (296 athlete entries, 126 medals): sport, event, category, state or team, and position. The cleaning rules are documented in [`data.py`](data.py).

## Tech stack

Python · Streamlit · pandas · Altair · scikit-learn (notebook only)
