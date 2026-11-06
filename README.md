# Will He Play?

A reproducible dataset of every NBA official injury-report listing, 2021-22 through 2025-26. Each
row is one player on one injury report for one game. Each row carries the features needed to predict
whether the player will play, plus the outcome.

The dataset (`data/dataset/will_he_play.csv`, about 2.0M rows, about 675 MB) is not stored in git. Rebuild it with
the script below.

## Rebuild the dataset

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt        # (Windows; use .venv/bin/pip elsewhere)
.venv/Scripts/python scripts/build_dataset.py        # download -> parse -> build -> dataset
```

| Stage | What it does |
|---|---|
| `download` | Fetches the official injury-report PDFs (`ak-static.cms.nba.com/referee/injury/`), the schedule, game logs, box scores and player lists from stats.nba.com |
| `parse` | Extracts every row of every PDF |
| `build` | Builds games and box scores, and matches report rows to games, teams and players (`name_overrides.csv` fixes known name mismatches) |
| `dataset` | Writes `data/dataset/will_he_play.csv` |

Run a single stage with `--stage <name>`. Every stage caches its work in `data/build/` (created only
when you rebuild; gitignored) and can be resumed. The first
full download is large (tens of thousands of PDFs and about 6,000 box scores) and is rate limited to about one request
per second per host, so expect it to take days. `--stage dataset --source-dir <data dir>` builds the
table from an existing build's `processed/listings.parquet`, `interim/games_base.parquet` and
`interim/box_players.parquet`.

## Rows

- **Included:** every row on a report published **before tip** that is matched to a regular-season
  game, a team and a player.
- **Excluded:** reports published after tip, "NOT YET SUBMITTED" placeholders and names that could not
  be matched to a player.
- **G League, personal and suspension rows are kept,** with `in_model = 0`.
- **Duplicates:** a player listed twice on one report keeps the later row.

Since 2023-24 reports are published every 15 minutes, so one player-game can have dozens of
near-identical rows. To fit a model, use the **checkpoint rows**: `at_T24h … at_T30m = 1` marks the
row from the team's latest report at or before that many hours before tip. For example, stack
`in_model == 1 & at_T90m == 1` rows, and the same for each checkpoint.

## Columns

| Column | Description |
|---|---|
| `row_id` | Row number |
| `season`, `game_id`, `game_date` | Season (e.g. 2025-26), NBA game ID, game date (ET) |
| `tip_time_utc` | Scheduled tip, UTC |
| `report_id`, `report_time_utc` | Report file name and its publication time (UTC) |
| `hourly_equivalent` | `True` for hourly reports and, in the 15-minute era, the report published at the same minute past the hour as the hourly ones were |
| `team_code`, `opponent`, `home` | Player's team, opponent, 1 if home |
| `person_id`, `player_name` | stats.nba.com PERSON_ID, name as printed on the report |
| `status` | Out / Doubtful / Questionable / Probable / Available |
| `reason_raw` | Reason text from the report |
| `reason_category` | injury / illness / injury_management / rest / g_league / not_with_team / personal_reasons / suspension / other_unclassified |
| `reason` | Model grouping: injury / illness / injury_management / rest / other |
| `prev_status` | Status at the previous checkpoint: the team's latest report at or before the next checkpoint further from tip. `Not listed` if the team's report then did not include him; `none` if no report covered the team yet or this report is more than 24 h out |
| `trend` | `prev_status` → `status`: Newly listed / Upgraded / Downgraded / Unchanged |
| `hours_to_tip` | Hours from this report to tip |
| `hours_on_report` | Hours since the player first appeared on a report for this game |
| `streak` | Consecutive team games (this season) the player was listed on any report for, this game included; G League rows don't count |
| `prev_game` | The team's previous game: `not_listed`, or listed and `listed_played` / `listed_sat` |
| `min_avg_last10` | Mean minutes over the player's last 10 games played, all tipping before this game; blank if none |
| `q_listed_before`, `q_played_before` | Earlier games in which he was listed Questionable (health reasons), and how many of those he played |
| `p_listed_before`, `p_played_before` | The same for Probable |
| `back_to_back` | 1 if his team played the previous day |
| `log_hours_to_tip` | log(max(hours_to_tip, 0.5)) |
| `log_streak` | log(1 + streak) |
| `minutes_z`, `minutes_missing` | (min_avg_last10 − 20) / 10 (0 if missing); 1 if `min_avg_last10` is blank |
| `log_hours_on_report` | log(1 + hours_on_report) |
| `q_record` | logit((q_played_before + 4·0.55) / (q_listed_before + 4)), his Questionable track record shrunk toward 55% |
| `p_record` | logit((p_played_before + 4·0.90) / (p_listed_before + 4)), his Probable track record shrunk toward 90% |
| `at_T24h` … `at_T30m` | 1 if this row is on the team's latest report at or before 24 h / 12 h / 6 h / 3 h / 90 min / 30 min before tip |
| `in_model` | 1 if status is Questionable / Probable / Doubtful and the reason is injury / illness / injury management / rest |
| `played` | **Outcome:** 1 if the player logged minutes in the game |
| `minutes_played` | Minutes played (0 if he did not play) |

**No leakage.** Every feature uses only reports published at or before the row's report and only
games that tipped before the row's game. Values do not depend on whether the player appears in
the game's box score. `played` and `minutes_played` are the only post-game columns.

## Model

`scripts/fit_model.py` fits the compact model, a logistic regression with 11 terms, on the
model-eligible checkpoint rows. It saves the weights to `models/will_he_play_glm.json` (committed),
along with each player's career Questionable / Probable record (`models/player_history.csv`).

```bash
.venv/Scripts/python scripts/fit_model.py
```

```
logit P(play) = status * log_hours_to_tip + status * minutes_z + trend + log_streak + reason
              + minutes_missing + back_to_back + log_hours_on_report + q_record + p_record + prev_game + team
```

The design matrix is built by `willheplay/model.py`, shared by fitting and scoring. Fitted on
2021-22 to 2024-25 and scored on the held-out 2025-26 season, the model reaches log loss 0.496,
AUC 0.817 and accuracy 73.2% (Questionable listings only: AUC 0.665, accuracy 62.7%).

## App

```bash
.venv/Scripts/streamlit run app.py --server.address 127.0.0.1
```

The app, **NBA - Will He Play?**, shows every game of the day with both teams side by side.

**Who is shown:** a player appears if his **first** listing for the game was Probable,
Questionable or Doubtful. He stays on the board whatever his status becomes. G League listings are
left out.

**Chance to play:**

- **Questionable / Probable / Doubtful:** the model.
- **Out:** 0%.
- **Available, or dropped from the report:** 100%.
- **After the game:** 100% if he played, 0% if not.

**Reason:** the text after the report's category prefix ("Injury/Illness - Left Ankle Sprain" shows as
"Left Ankle Sprain").

**Updates:** the app updates itself. Every minute it checks whether the NBA has published a new
injury report (one comes out every 15 minutes), and it rescores as soon as one appears. The schedule,
box scores and game status refresh every 30 minutes, and the page redraws every 30 seconds. The live
pipeline is `willheplay/live.py`; its downloads are cached in `data/live/` (gitignored).

## Source

Derived from the NBA's official injury reports and stats.nba.com. The data pipeline is adapted from the
NBA injury-report study this dataset accompanies.
