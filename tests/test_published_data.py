"""The JSON the site reads: shape, ranges, and whether the numbers agree with each other."""
import json
import math
from datetime import date, datetime
from pathlib import Path

import pytest

from fetch_data import PLAYERS
from seasons import games_possible, get_current_season

DATA = Path(__file__).resolve().parent.parent / "nba_dashboard" / "data"
load = lambda name: json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(f"{name}.json holds {c}"))
META, ZONES = load("meta"), load("zones")
FETCHED = datetime.fromisoformat(META["fetched_at"])


@pytest.fixture(scope="module", params=list(PLAYERS))
def player(request):
    return request.param, load(request.param)


def test_meta_matches_the_registry():
    assert [p["key"] for p in META["players"]] == list(PLAYERS)
    assert META["current_season"] == get_current_season(FETCHED)
    assert META["prev_season"] < META["current_season"] and META["prev2_season"] < META["prev_season"]


def test_player_file(player):
    key, p = player
    assert p["player_name"] == PLAYERS[key]["name"] and p["team_full"] == PLAYERS[key]["team_full"]
    seasons = [r["SEASON_ID"] for r in p["career"]]
    assert seasons == sorted(set(seasons)) and seasons[0] >= PLAYERS[key]["draft_season"]


def test_box_scores_are_possible(player):
    _, p = player
    for season, games in p["game_logs"].items():
        first, last = date(int(season[:4]), 10, 1), date(int(season[:4]) + 1, 7, 1)
        days = [date.fromisoformat(g["GAME_DATE"]) for g in games]
        assert days == sorted(set(days)), f"{season}: games out of order or two on one day"
        assert first <= days[0] and days[-1] <= min(last, FETCHED.date())
        assert len(games) <= games_possible(season, FETCHED)
        for g in games:
            assert g["WL"] in ("W", "L")
            assert 0 <= g["MIN"] <= 65 and 0 <= g["FGM"] <= g["FGA"] and 0 <= g["FG3M"] <= g["FG3A"] <= g["FGA"] and 0 <= g["FTM"] <= g["FTA"]
            assert g["PTS"] == 2 * g["FGM"] + g["FG3M"] + g["FTM"], g


def test_career_row_agrees_with_the_games(player):
    _, p = player
    rows = {r["SEASON_ID"]: r for r in p["career"]}
    for season, games in p["game_logs"].items():
        row = rows[season]
        assert row["GP"] == len(games)
        for stat in ("PTS", "REB", "AST"):
            assert math.isclose(row[stat], sum(g[stat] for g in games) / len(games), abs_tol=.06), (season, stat)


def test_shots(player):
    _, p = player
    for season, chart in p["shot_charts"].items():
        n, made = len(chart["points"]), sum(s["made"] for s in chart["points"])
        games = p["game_logs"].get(season)
        if games:       # the shot feed misses a few attempts, never adds one
            fga, fgm = sum(g["FGA"] for g in games), sum(g["FGM"] for g in games)
            assert .85 * fga <= n <= fga and .85 * fgm <= made <= fgm, f"{season}: {n} of {fga} shots, {made} of {fgm} made"
        assert len(chart["zones"]) == len(ZONES) == 12
        assert sum(z["fga"] for z in chart["zones"]) <= n
        for z in chart["zones"]:
            assert 0 <= z["fgm"] <= z["fga"] and (z["pct"] is None) == (z["fga"] == 0)


def test_league_tables_carry_the_right_season():
    s = load("shared")
    for part, rows in (("allstar_race", s["allstar_race"]["stats"]), ("league_ft", s["league_ft"]["leaders"])):
        assert rows and max(r["GP"] for r in rows) <= games_possible(s[part]["season"], FETCHED), f"{part} is labelled {s[part]['season']} but has too many games for it"
    t = s["league_trends"]
    assert t["season"] and [len(t[k]) for k in ("heliocentric", "drives", "misc", "passing")] == [30, 10, 10, 10]
