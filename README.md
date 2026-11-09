# Will He Play?

A live board of every NBA player listed **Probable, Questionable or Doubtful** on the league's official
injury report, with the chance that player actually plays tonight.

![Will He Play? board](docs/screenshot.png)

- **Schedule view:** every game of the day, each team's listed players under it.
- **List view:** one sortable table of every listed player, least likely to play first. Click a column header to
  sort by it; click again to reverse.
- **Why this number?** The **?** next to each percentage explains it in plain language, for example:
  *"Questionable players play 53% of the time. Higher because: listed 11 games in a row, played through it last
  game; on the report since yesterday; has played 22 of 36 games when listed Questionable."*
- **Always current:** the NBA publishes a report every 15 minutes. At each slot the app checks once a second
  until the new report appears (usually within seconds), then rescores.
- Players listed **Out** are not shown. Players upgraded to Available or dropped from the report stay on the
  board, dimmed. After a game ends, each player shows whether they played.

## Run it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # macOS / Linux: .venv/bin/python
.venv/Scripts/python server.py
```

Open http://127.0.0.1:8501. The fitted model is in `models/`, so nothing needs to be rebuilt. The first update
downloads today's injury reports and this season's schedule and box scores, which takes a minute or two.

## The model

A penalised logistic regression with cubic splines on the numeric inputs and every pairwise interaction
(`willheplay/model.py`). It is fitted on every Probable / Questionable / Doubtful listing from the **2021-22
through 2025-26 regular seasons**, taken at six checkpoints before tip (24 h, 12 h, 6 h, 3 h, 90 min, 30 min):
67,708 rows.

| Input | Meaning |
|---|---|
| Status | Probable, Questionable or Doubtful |
| Hours to tip | how long before tip-off the report was published |
| Trend | newly listed, upgraded, downgraded or unchanged since the previous checkpoint |
| Reason | injury, illness, injury management, rest, personal, suspension, other |
| Recent minutes | average minutes over the player's last 10 games played (or none) |
| Listing streak, previous game | consecutive games listed; whether the player played or sat last game while listed |
| Hours on report | time since the player was first listed for this game |
| Questionable record | how often the player has played through a Questionable tag, shrunk toward the league rate |
| Back-to-back | the team played the day before |
| Team | a team effect |

**COVID listings are excluded.** "Health and Safety Protocols" listings (about 32,000 rows in 2021-22 and 2022-23)
and COVID-recovery listings are removed before anything is computed, so they neither train the model nor count in
any player's history.

### Accuracy

Each season from 2022-23 on is scored by a model fitted only on earlier seasons (55,611 held-out listings):

| | Log loss | Brier | AUC |
|---|---|---|---|
| **This model** | **0.501** | **0.170** | **0.815** |
| Status only (each status's historical play rate) | 0.544 | 0.187 | 0.724 |

| Status | Listings | Played | Model AUC |
|---|---|---|---|
| Probable | 13,940 | 91% | 0.765 |
| Questionable | 36,612 | 53% | 0.672 |
| Doubtful | 5,059 | 3% | 0.598 |

Predictions sharpen toward tip (AUC 0.784 at 24 h, 0.834 at 30 min) and are well calibrated: listings given
40-60% played 51% of the time, 75-90% played 83%. The weakest spot is Doubtful, where the model says about 5%
and 3% actually play.

**Why this model:** it was compared, on the same held-out seasons, with the previous GLM, LightGBM, a random
forest and the status-only baseline. It beat the GLM, the random forest and the baseline clearly and tied
LightGBM (log loss 0.503 vs 0.504, difference not significant), and it is the simplest of the two, so it is the
one kept. Full metrics, by season and checkpoint, are saved in `models/will_he_play.json`.

## Reproduce everything from scratch

```bash
.venv/Scripts/python scripts/build_dataset.py     # download -> parse -> build -> dataset
.venv/Scripts/python scripts/fit_model.py         # accuracy above + the model in models/
```

`build_dataset.py` downloads every official injury-report PDF (`ak-static.cms.nba.com/referee/injury/`) and the
schedules, game logs and box scores from stats.nba.com, parses the PDFs, matches every row to a game, team and
player (`name_overrides.csv` fixes the few names that don't match), and writes:

- `data/dataset/will_he_play.csv`: the training table (one row per listing per checkpoint, 17 MB)
- `data/dataset/player_history.csv`: each player's career Questionable record, used by the live board

Everything is cached in `data/build/` and resumable. The download is rate-limited to about one request per second,
so a first run takes about a day. It also downloads 2020-21, the first post-bubble season, but the dataset and
model use only 2021-22 onward (`MODEL_SEASONS` in `willheplay/pipeline/config.py`). `fit_model.py` is
deterministic: rerunning it on the same data gives a byte-identical model.

**No leakage:** every feature uses only reports published at or before the listing and games that tipped before
it. `played` (from the box score) is the only post-game column.

## Repository

```
server.py                  web server + background updater (python server.py)
web/                       the page: React, no build step (index.html, app.js, styles.css)
willheplay/model.py        the model, its inputs, and the plain-language explanations
willheplay/dataset.py      features for every listing, and the training table
willheplay/live.py         today's board: fetch reports, score, write data/live/board_<date>.json
willheplay/pipeline/       download, parse and match the reports and box scores
scripts/build_dataset.py   rebuild the data from scratch
scripts/fit_model.py       evaluate and fit the model
models/                    the fitted model, its metrics, and players' career records
```
