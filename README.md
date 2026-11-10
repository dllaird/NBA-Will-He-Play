# Will He Play?

A live board of every NBA player listed **Probable, Questionable or Doubtful** on the league's official injury
report, with the chance each one actually plays tonight.

![Will He Play? board](docs/screenshot.png)

- **List** (default): every listed player in one sortable table, least likely to play first.
- **Schedule**: today's games, with each team's listed players under it.
- **?** next to a percentage explains it in plain language, e.g. *"Questionable players play 53% of the time.
  Higher because: listed 11 games in a row, played through it last game."*
- The NBA publishes a report every 15 minutes; the board picks each one up within seconds of release.
- Players listed **Out** aren't shown. Players upgraded or dropped from the report stay on the board, dimmed, and
  after a game each player shows whether they played.

## Run it

Needs Python 3 and Node.js.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # macOS / Linux: .venv/bin/python
npm install && npm run build
.venv/Scripts/python server.py
```

Open http://127.0.0.1:8501. The fitted model ships in `models/`, so nothing needs training. The first update
downloads today's reports and this season's schedule and box scores (a minute or two).

To work on the page with hot reload, keep `server.py` running and run `npm run dev` (http://localhost:5173).

## The model

A penalised **logistic regression with cubic splines** on the numeric inputs and every pairwise interaction
(`willheplay/model.py`). It's trained on every Probable / Questionable / Doubtful listing from the **2021-22 to
2025-26** regular seasons, taken at six points before tip-off (24 h down to 30 min): 67,708 rows. COVID
("Health and Safety Protocols") listings are excluded.

Inputs: status, hours to tip, trend since the last report (new / upgraded / downgraded / unchanged), reason
(injury, illness, rest, ...), recent minutes, how many games in a row the player has been listed and whether they
played last time, hours on the report, the player's record when Questionable, back-to-back, and team.

**Accuracy**, on 55,611 listings from 2022-23 on, each season scored by a model trained only on earlier seasons:

| | Log loss | Brier | AUC |
|---|---|---|---|
| **This model** | **0.501** | **0.170** | **0.815** |
| Status only (historical play rate per status) | 0.544 | 0.187 | 0.724 |

It's well calibrated (listings given 40-60% played 51% of the time; 75-90% played 83%) and sharpens toward tip
(AUC 0.78 at 24 h, 0.83 at 30 min). Its weakest spot is Doubtful: it says about 5%, and 3% play. Full metrics by
season, status and checkpoint are in `models/will_he_play.json`.

## Rebuild from scratch

```bash
.venv/Scripts/python scripts/build_dataset.py     # download + parse every injury report, games and box scores
.venv/Scripts/python scripts/fit_model.py         # evaluate, then fit and save the model to models/
```

The download is rate-limited (about one request a second), so the first run takes about a day; everything is
cached in `data/` and resumable. Every feature uses only information available before the listing, so there's
no leakage, and `fit_model.py` is deterministic.

## Repository

```
server.py              web server + background updater
web/                   the page (React, TypeScript, Tailwind, shadcn/ui; built with Vite)
willheplay/model.py    the model and its plain-language explanations
willheplay/live.py     today's board: fetch reports, score, write data/live/board_<date>.json
willheplay/dataset.py  features and the training table
willheplay/pipeline/   download, parse and match reports, games and box scores
scripts/               rebuild the dataset, fit the model
models/                fitted model, metrics, players' Questionable records
```
