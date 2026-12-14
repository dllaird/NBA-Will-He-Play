# Will He Play?

A live board of every NBA player listed **Probable, Questionable or Doubtful** on the league's official injury
report, with the chance each one actually plays tonight.

- **List** (default): every listed player in one sortable table, least likely to play first.
- **Schedule**: today's games, with each team's listed players under it.
- **Model** dropdown switches every percentage between the models: Spline (default), GLM, or Status only (the
  raw historical play rate for Probable, Questionable or Doubtful).
- **?** next to a percentage explains it in plain language, e.g. *"Questionable players play 53% of the time.
  Higher because: listed 11 games in a row, played through it last game."*
- The NBA publishes a report every 15 minutes; the board picks each one up within seconds of release.
- Players listed only **Out** aren't shown. Players who were on the board earlier in the day stay on it, dimmed:
  those ruled Out move to the top, those upgraded or dropped from the report to the bottom. After a game each
  player shows whether they played.

## Run it

Needs Python 3 and Node.js.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # macOS / Linux: .venv/bin/python
npm install && npm run build
.venv/Scripts/python server.py
```

Open http://127.0.0.1:8501. The fitted models ship in `models/`, so nothing needs training. The first update
downloads today's reports and this season's schedule and box scores (a minute or two).

To work on the page with hot reload, keep `server.py` running and run `npm run dev` (http://localhost:5173).

## The models

Three models ship in `models/`, and the server scores every player with each. All are logistic regressions on
the same inputs (`willheplay/model.py`):

- **spline** (default): cubic splines on the numeric inputs, plus every pairwise interaction.
- **glm**: the original compact model. Every input enters linearly, plus status x hours-to-tip and
  status x recent minutes.
- **status**: status alone, so each player gets the historical play rate for their tag (Probable 91%,
  Questionable 53%, Doubtful 3%). The baseline the other two are measured against.

`python server.py --model glm` makes the GLM the page's default.

All are trained on every Probable / Questionable / Doubtful listing from the **2021-22 to 2025-26** regular seasons, taken at six points before tip-off (24 h down to 30 min): 67,708 rows. COVID
("Health and Safety Protocols") listings are excluded.

Inputs: status, hours to tip, trend since the last report (new / upgraded / downgraded / unchanged), reason
(injury, illness, rest, ...), recent minutes, how many games in a row the player has been listed and whether they
played last time, hours on the report, the player's record when Questionable, back-to-back, and team.

**Accuracy**, on 55,611 listings from 2022-23 on, each season scored by a model trained only on earlier seasons:

| | Log loss | Brier | AUC |
|---|---|---|---|
| **Spline** | **0.501** | **0.170** | **0.815** |
| GLM | 0.507 | 0.173 | 0.808 |
| Status only | 0.544 | 0.187 | 0.724 |

The spline model is well calibrated (listings given 40-60% played 51% of the time; 75-90% played 83%) and sharpens toward tip
(AUC 0.78 at 24 h, 0.83 at 30 min). Its weakest spot is Doubtful: it says about 5%, and 3% play. Full metrics by
season, status and checkpoint are in `models/<name>.json`.

## Create your own model

A model is one function in `willheplay/model.py` that returns an unfitted scikit-learn classifier. It is given
the table from `prepare()`: four text columns (`status`, `trend`, `reason`, `prev_game`), `team_code`, and the
numeric columns in `NUMERIC`. For example, gradient boosting:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

def make_boost(C: float):          # C is the penalty the fit script tunes; ignore it if the model has none
    columns = ColumnTransformer([
        ("factors", _onehot([LEVELS[c] for c in LEVELS]), list(LEVELS)),
        ("numeric", "passthrough", NUMERIC)])
    return make_pipeline(columns, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05))

ARCHS = {
    ...
    "boost": ("gradient boosting", make_boost),
}
```

Then fit it:

```bash
.venv/Scripts/python scripts/fit_model.py --model boost
```

That prints its out-of-sample accuracy next to the status-only baseline and saves `models/boost.joblib` and
`models/boost.json`. Restart `server.py` and the model is in the dropdown, with its accuracy and the same
plain-language explanations (they only need the model's predictions). To feed it a new input, add the column
in `prepare()`.

Fitting needs the training table, `data/dataset/will_he_play.csv`, which is not in the repository: build it
once with the first command below.

## Rebuild from scratch

```bash
.venv/Scripts/python scripts/build_dataset.py     # download + parse every injury report, games and box scores
.venv/Scripts/python scripts/fit_model.py         # evaluate, then fit and save the spline model to models/
.venv/Scripts/python scripts/fit_model.py --model glm      # and --model status
```

The download is rate-limited (about one request a second), so the first run takes about a day; everything is
cached in `data/` and resumable. Every feature uses only information available before the listing, so there's
no leakage, and `fit_model.py` is deterministic.

## Repository

```
server.py              web server + background updater
web/                   the page (React, TypeScript, Tailwind, shadcn/ui; built with Vite)
willheplay/model.py    the models and their plain-language explanations
willheplay/live.py     today's board: fetch reports, score, write data/live/board_<date>.json
willheplay/dataset.py  features and the training table
willheplay/pipeline/   download, parse and match reports, games and box scores
scripts/               rebuild the dataset, fit a model
models/                fitted models, their metrics, players' Questionable records
```
