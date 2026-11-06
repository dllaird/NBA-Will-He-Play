# NBA - Will He Play?

**Will He Play** is a live dashboard that shows the probability that each player listed on the NBA's
official injury report actually plays that night. It shows every player listed Probable, Questionable or Doubtful for today's
games, and keeps him on the board as his status changes. The probabilities come from a logistic
regression trained on **every official injury-report listing from the 2021-22 through 2025-26 regular
seasons**: about 2.0 million player-report rows, of which 67,087 are used to fit the model.

The dashboard updates itself: it checks for a new injury report every minute (the NBA publishes one
every 15 minutes) and rescores as soon as one appears.

## Repository

```
app.py                     Streamlit dashboard
scripts/build_dataset.py   rebuilds data/dataset/will_he_play.csv from the NBA's public sources
scripts/fit_model.py       fits the model and saves its weights to models/
models/                    fitted weights (will_he_play_glm.json) and career records (player_history.csv)
willheplay/                dataset builder, model, live pipeline, report download/parsing
data/                      not in git: the dataset and caches are rebuilt by the scripts
```

## Quick start: run the dashboard

The fitted weights are committed, so the dashboard runs without rebuilding the dataset.

```bash
git clone https://github.com/dllaird/NBA-Will-He-Play.git
cd NBA-Will-He-Play
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows; use .venv/bin/pip on macOS / Linux
.venv/Scripts/streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. The first update downloads this season's injury reports and box scores, which takes a
few minutes.

### What the dashboard shows

- **Every game of the day,** with the two teams side by side.
- **Who appears:** a player appears if his **first** listing for the game was Probable, Questionable or Doubtful.
  He stays on the board whatever his status becomes later, for example `Q → Out` or `P → Avail`.
- **G League listings** are left out.
- **Reason:** the injury or other reason, without the report's category prefix
  ("Injury/Illness - Left Ankle Sprain" shows as "Left Ankle Sprain").
- **Chance to play:**

| Situation | Chance to play |
|---|---|
| Questionable / Probable / Doubtful (injury, illness, injury management, rest) | the model |
| Questionable / Probable / Doubtful (other reasons, e.g. personal) | historical play rate for that status |
| Downgraded to Out | 0% |
| Upgraded to Available, or dropped from the report | 100% |
| After the game | 100% if he played, 0% if not |

## Reproduce the data and the model

### 1. Rebuild the dataset

```bash
.venv/Scripts/python scripts/build_dataset.py          # download -> parse -> build -> dataset
```

| Stage | What it does |
|---|---|
| `download` | Fetches every official injury-report PDF (`ak-static.cms.nba.com/referee/injury/`), plus the schedule, game logs, box scores and player lists from stats.nba.com |
| `parse` | Extracts every row of every PDF |
| `build` | Builds games and box scores, and matches report rows to games, teams and players (`name_overrides.csv` fixes known name mismatches) |
| `dataset` | Writes `data/dataset/will_he_play.csv` |

- **Single stages:** run one with `--stage <name>`.
- **Caching:** every stage caches its work in `data/build/` and can be resumed.
- **First run:** the first full download is large (tens of thousands of PDFs and about 6,000 box scores). It is
  rate limited to about one request per second per host, so expect it to take days.
- **Existing build:** `--stage dataset --source-dir <data dir>` builds the table from an existing build's
  `processed/listings.parquet`, `interim/games_base.parquet` and `interim/box_players.parquet`.

### 2. Fit the model

```bash
.venv/Scripts/python scripts/fit_model.py
```

The script:

1. Fits on 2021-22 to 2024-25 and scores the held-out 2025-26 season (the accuracy below).
2. Refits on all five seasons.
3. Writes `models/will_he_play_glm.json` (coefficients, fallback rates and metrics) and
   `models/player_history.csv` (career Questionable / Probable records, used when scoring a new
   season).

The dashboard reads these two files.

## The model

A logistic regression with a team fixed effect, fitted to every model-eligible listing at six
checkpoints before tip: 24 h, 12 h, 6 h, 3 h, 90 min and 30 min. A listing is model-eligible if it is
Questionable, Probable or Doubtful with an injury, illness, injury-management or rest reason.

```
logit P(play) = β0
              + α[status] + γ[status] · log_hours_to_tip
              + β[status] · minutes_z + β · minutes_missing
              + δ[trend] + η[reason] + κ[prev_game]
              + β · log_streak + β · log_hours_on_report
              + β · q_record + β · p_record + β · back_to_back
              + u[team]
```

where

- `log_hours_to_tip` = log(max(hours from the report to tip, 0.5))
- `minutes_z` = (average minutes over the last 10 games played − 20) / 10; `minutes_missing` = 1 if he
  has no earlier game
- `trend` = status change since the previous checkpoint (Unchanged, Newly listed, Upgraded,
  Downgraded)
- `prev_game` = the team's previous game: not listed, listed and played, listed and sat out
- `log_streak` = log(1 + consecutive team games listed)
- `log_hours_on_report` = log(1 + hours since he first appeared on a report for this game)
- `q_record` = logit((Questionable games played + 2.2) / (Questionable games listed + 4)), his record of
  playing through a Questionable tag, shrunk toward 55%
- `p_record` = logit((Probable games played + 3.6) / (Probable games listed + 4)), shrunk toward 90%

The reference levels are Questionable, Unchanged, injury, not listed and ATL.

### Coefficients (fitted on 2021-22 to 2025-26, log-odds)

| Term | Estimate | Term | Estimate |
|---|---|---|---|
| Intercept | −1.644 | Minutes, `minutes_z` | 0.318 |
| Probable | +2.470 | × Probable | +0.643 |
| Doubtful | −4.861 | × Doubtful | −0.198 |
| `log_hours_to_tip` | 0.092 | No recent minutes | −0.522 |
| × Probable | −0.234 | `log_streak` | 0.326 |
| × Doubtful | +0.611 | `log_hours_on_report` | 0.297 |
| Trend: newly listed | 0.296 | `q_record` | 0.391 |
| Trend: upgraded | 0.260 | `p_record` | 0.067 |
| Trend: downgraded | −1.371 | Back-to-back | 0.367 |
| Reason: illness | 0.185 | Previous game: listed, played | 0.398 |
| Reason: injury management | 0.166 | Previous game: listed, sat | 0.308 |
| Reason: rest | −1.446 | Team (29 indicators) | see `models/will_he_play_glm.json` |

The "× Probable" and "× Doubtful" rows are added to the Questionable slope above them.

### Accuracy (held-out 2025-26 season, model trained on 2021-22 to 2024-25)

| Listings scored | n | Log loss | Brier | AUC | Accuracy |
|---|---|---|---|---|---|
| **All Q / P / D, every checkpoint** | 12,032 | **0.496** | **0.169** | **0.817** | **73.2%** |
| Questionable only | 8,021 | 0.650 | 0.229 | 0.665 | 62.7% |
| Status-only baseline (each status's historical play rate) | 12,032 | 0.532 | 0.184 | 0.737 | 68.0% |

By checkpoint:

| Checkpoint | 24 h | 12 h | 6 h | 3 h | 90 min | 30 min |
|---|---|---|---|---|---|---|
| AUC | 0.761 | 0.771 | 0.827 | 0.845 | 0.858 | 0.853 |
| Accuracy | 68.5% | 69.3% | 73.8% | 75.6% | 77.0% | 77.2% |

The model's predictions sharpen as tip approaches. Compared with knowing only a player's status, it
raises AUC from 0.737 to 0.817 and accuracy from 68.0% to 73.2%. Questionable listings are the hard
case: roughly half of those players play, and the model separates them with an AUC of 0.665.

## The dataset: `data/dataset/will_he_play.csv`

The dataset has one row per player per injury report per game: about 2.0 million rows and 675 MB. It is not in git;
rebuild it with `scripts/build_dataset.py`.

**Which rows are included:**
- **Included:** every row on a report published **before tip** that is matched to a regular-season
  game, a team and a player.
- **Excluded:** reports published after tip, "NOT YET SUBMITTED" placeholders, and names that could not
  be matched.
- **Kept but flagged:** G League, personal and suspension rows stay in the file with `in_model = 0`.
- **Duplicates:** a player listed twice on one report keeps the later row.

**Checkpoint rows.** Since December 22, 2025 reports come every 15 minutes (hourly before), so one player-game can have dozens
of near-identical rows. The model is fitted on the **checkpoint rows**: `at_T24h … at_T30m = 1` marks the row from the
team's latest report at or before that many hours before tip.

| Column | Description |
|---|---|
| `row_id` | Row number |
| `season`, `game_id`, `game_date` | Season (e.g. 2025-26), NBA game ID, game date (ET) |
| `tip_time_utc` | Scheduled tip, UTC |
| `report_id`, `report_time_utc` | Report file name and its publication time (UTC) |
| `hourly_equivalent` | `True` for every report before December 22, 2025, when reports were hourly (published around :30). From that date reports come every 15 minutes, and only the :30 report each hour is `True`. Filtering to `True` gives one report per hour across all five seasons |
| `team_code`, `opponent`, `home` | Player's team, opponent, 1 if home |
| `person_id`, `player_name` | stats.nba.com PERSON_ID, name as printed on the report |
| `status` | Out / Doubtful / Questionable / Probable / Available |
| `reason_raw` | Reason text from the report |
| `reason_category` | injury / illness / injury_management / rest / g_league / not_with_team / personal_reasons / suspension / other_unclassified |
| `reason` | Model grouping: injury / illness / injury_management / rest / other |
| `prev_status` | Status at the previous checkpoint: the team's latest report at or before the next checkpoint further from tip. `Not listed` if that report did not include him; `none` if no report covered the team yet or this report is more than 24 h out |
| `trend` | `prev_status` → `status`: Newly listed / Upgraded / Downgraded / Unchanged |
| `hours_to_tip` | Hours from this report to tip |
| `hours_on_report` | Hours since the player first appeared on a report for this game |
| `streak` | Consecutive team games (this season) he was listed on any report for, this game included; G League rows don't count |
| `prev_game` | The team's previous game: `not_listed`, or listed and `listed_played` / `listed_sat` |
| `min_avg_last10` | Mean minutes over his last 10 games played, all tipping before this game; blank if none |
| `q_listed_before`, `q_played_before` | Earlier games in which he was listed Questionable (health reasons), and how many of those he played |
| `p_listed_before`, `p_played_before` | The same for Probable |
| `back_to_back` | 1 if his team played the previous day |
| `log_hours_to_tip`, `log_streak`, `minutes_z`, `minutes_missing`, `log_hours_on_report`, `q_record`, `p_record` | Model-ready features, defined above |
| `at_T24h` … `at_T30m` | 1 if this row is on the team's latest report at or before 24 h / 12 h / 6 h / 3 h / 90 min / 30 min before tip |
| `in_model` | 1 if status is Questionable / Probable / Doubtful and the reason is injury / illness / injury management / rest |
| `played` | **Outcome:** 1 if the player logged minutes in the game |
| `minutes_played` | Minutes played (0 if he did not play) |

**No leakage.** Every feature uses only reports published at or before the row's report and only
games that tipped before the row's game. Values do not depend on whether the player appears in the
game's box score. `played` and `minutes_played` are the only post-game columns.

## Source

Derived from the NBA's official injury reports and stats.nba.com. The data pipeline is adapted from
an NBA injury-report study of the same five seasons. This project is not affiliated with the NBA.
