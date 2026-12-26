# Israeli NBA Analytics

A daily-refreshed dashboard for the Israeli NBA players: Deni Avdija (Portland), Ben Saraf and Danny Wolf (Brooklyn) and Emanuel Sharp (Sacramento). English and Hebrew.

**[Open the site](https://rshiri.github.io/nba-dashboard/)** · [Deni's shot map](https://rshiri.github.io/nba-dashboard/nba_dashboard/index.html#shots/deni_avdija) · [More projects](https://rshiri.github.io/)

![Shot map of Deni Avdija's 2026-27 season](nba_dashboard/og.png)

## What it answers

| Page | Question |
|---|---|
| Dashboard | Is he ahead of last season at the same number of games? Then every game of the last three seasons |
| Career Analysis | How did his role and efficiency grow? Per game, per 36 minutes, usage, true shooting |
| Shot Maps | Where does he shoot from and how well? Single shots or 12 zones, two seasons side by side |
| Deep Dive | How does he compare with a fixed group of 24 All-Stars? |
| League Trends | Who drives, creates threes and draws fouls the most, and how much each team leans on its star |

The Dashboard page also lists how fresh each number is, because not every source is up to date.

## How it works

```mermaid
flowchart LR
  A["GitHub Action<br/>every day"] --> B["fetch_data.py<br/>stats.nba.com"]
  B --> C{"This season's<br/>games there?"}
  C -- no --> D["espn_refresh.py<br/>ESPN public feeds"]
  C -- yes --> E["nba_data.pkl"]
  D --> E
  E --> F["build_data.py<br/>small JSON files"]
  S["league_snapshots/<br/>finished seasons"] -. "if the live tables are empty" .-> F
  F --> G["static page<br/>Plotly in the browser"]
```

No server and no build step: GitHub Pages serves the page and the JSON.

## When a source fails

stats.nba.com stopped answering automated requests in October 2026. What the project does about it:

- **Games and shots** of the running season come from ESPN. Its shot coordinates are converted to the NBA's court system and zones. ESPN lists no location for some shots, and the page says how many.
- **True shooting** of the running season is worked out from the box scores. Usage rate cannot be, so it stops at last season.
- **League tables** keep the last good version. Each table carries the season it is from, and the page prints that season. Before December 2026 the page labelled last season's All-Star numbers as this season's; a test now guards against it.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

They cover the October season change, the rule that tells last season's table from this one's, the builder on made-up data, and the published JSON itself: points must equal 2 × field goals + threes + free throws in every game, season averages must match the games, dates and minutes must be possible. They run on every push and pull request and never call the NBA or ESPN.

## Run it

```bash
python -m http.server 8000      # then open http://localhost:8000/nba_dashboard/index.html
python fetch_data.py            # fetch (needs requirements.txt)
python espn_refresh.py          # fill the running season from ESPN
python build_data.py            # write nba_dashboard/data/*.json
```

To follow another player, add an entry to `PLAYERS` in `fetch_data.py` (NBA id, team, draft season) and the ESPN id in `espn_refresh.py`.

## Where things are

| Path | Holds |
|---|---|
| `nba_dashboard/` | the site: one page, its script, text in two languages, data |
| `fetch_data.py`, `espn_refresh.py`, `build_data.py`, `seasons.py` | the pipeline |
| `.github/workflows/update_data.yml` | the daily refresh |
| `app.py`, `auto_update.py`, `DEPLOYMENT_GUIDE.md` | the first version, a Streamlit app. Kept for reference |

## Limits

- "Points created" is assists × 2.3, a rough estimate.
- The what-if chart (Deni at Luka Dončić's usage) uses fixed numbers from early 2025-26.
- The All-Star group is a list chosen by hand, `ALL_STAR_NAMES` in `fetch_data.py`.

Data: NBA stats through [nba_api](https://github.com/swar/nba_api), and ESPN. A personal, non-commercial project, not connected to the NBA.
