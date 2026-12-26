"""The builder and the refresh logic, on small made-up tables."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import build_data
import espn_refresh
import fetch_data

DECEMBER = datetime(2026, 12, 25)


def logs(points, fga=10, fgm=5):
    n = len(points)
    return pd.DataFrame({"GAME_DATE": pd.date_range("2026-10-21", periods=n), "MIN": [30] * n, "PTS": points, "REB": [5] * n,
                         "AST": [4] * n, "STL": [1] * n, "BLK": [0] * n, "TOV": [2] * n, "FGM": [fgm] * n, "FGA": [fga] * n,
                         "FG3M": [1] * n, "FG3A": [4] * n, "FTM": [3] * n, "FTA": [4] * n})


def career(gp=2, pts=1.0):
    return pd.DataFrame({"SEASON_ID": ["2025-26", "2026-27"], "GP": [60, gp], "MIN": [30.0, 1.0], "PTS": [20.0, pts], "REB": [5.0, 1.0],
                         "AST": [4.0, 1.0], "STL": [1.0, 1.0], "BLK": [0.0, 0.0], "TOV": [2.0, 1.0], "FG_PCT": [.5, .1], "FG3_PCT": [.3, .1], "FT_PCT": [.8, .1]})


def test_running_season_is_patched_from_the_game_logs():
    out = build_data.patch_current_season(career(), logs([20, 30, 10]), "2026-27").set_index("SEASON_ID")
    assert out.loc["2026-27", "GP"] == 3
    assert out.loc["2026-27", "PTS"] == pytest.approx(20)
    assert out.loc["2026-27", "FG_PCT"] == pytest.approx(.5)
    assert out.loc["2025-26", "PTS"] == 20


def test_patch_never_goes_back_to_fewer_games():
    out = build_data.patch_current_season(career(gp=9, pts=17.0), logs([20, 30]), "2026-27").set_index("SEASON_ID")
    assert out.loc["2026-27", "GP"] == 9 and out.loc["2026-27", "PTS"] == 17


def test_records_are_plain_json():
    df = pd.DataFrame({"d": pd.to_datetime(["2026-12-01", None]), "x": [np.float64(1.5), np.nan], "n": ["a", None]})
    rows = build_data.clean_records(df)
    assert json.loads(json.dumps(rows, allow_nan=False)) == [{"d": "2026-12-01", "x": 1.5, "n": "a"}, {"d": None, "x": None, "n": None}]
    assert build_data.clean_records(pd.DataFrame()) == []


def test_every_shot_lands_in_a_zone():
    spots = [(0, 20, False), (0, 90, False), (-100, 60, False), (150, 100, False), (0, 200, False), (-228, 40, True), (228, 40, True),
             (0, 255, True), (170, 190, True), (-170, 190, True)]
    rows = []
    for x, y, three in spots:
        basic, area, _ = espn_refresh.classify_zone(x, y, three)
        rows.append({"LOC_X": x, "LOC_Y": y, "EVENT_TYPE": "Made Shot", "SHOT_ZONE_BASIC": basic, "SHOT_ZONE_AREA": area, "SHOT_MADE_FLAG": 1, "SHOT_ATTEMPTED_FLAG": 1})
    out = build_data.build_shot_chart_json(pd.DataFrame(rows))
    assert len(out["points"]) == len(spots)
    assert sum(z["fga"] for z in out["zones"]) == len(spots)
    assert {z["name"] for z in out["zones"] if z["fga"]} >= {"Restricted Area", "Left Corner 3", "Right Corner 3", "AB3 Center", "AB3 LC", "AB3 RC"}


def league(gp):
    return pd.DataFrame({"PLAYER_NAME": ["A", "B"], "GP": gp, "PTS": [20.0, 25.0], "FTM": [100, 200], "FTA": [120, 230]})


def test_last_seasons_numbers_never_get_this_seasons_label():
    """The fault this guards: from October 2026 the race tab said 2026-27 over 2025-26 numbers."""
    data = {"allstar_stats_26": league([61, 80]), "league_ft_stats": league([64, 70])}
    out = build_data.build_shared(data, {}, "2026-27", "2024-25", DECEMBER)
    assert out["allstar_race"]["season"] == "2025-26" and out["league_ft"]["season"] == "2025-26"
    assert out["league_ft"]["leaders"][0]["PLAYER_NAME"] == "B"
    out = build_data.build_shared({"allstar_stats_26": league([28, 27]), "league_ft_stats": league([28, 27])}, {}, "2026-27", "2024-25", DECEMBER)
    assert out["allstar_race"]["season"] == "2026-27"


def test_a_stored_season_wins_over_the_guess():
    data = {"allstar_stats_26": league([80, 81]), "data_seasons": {"race": "2025-26"}}
    out = build_data.build_shared(data, {}, "2026-27", "2024-25", datetime(2027, 4, 20))    # late April: the calendar cannot tell
    assert out["allstar_race"]["season"] == "2025-26"


def test_league_trends_fall_back_to_the_finished_season():
    assert build_data.build_trends({}, {}, "2026-27")["season"] == "2025-26"
    live = {key: pd.DataFrame({"PLAYER_NAME": ["A"], rank: [1.0]}) for key, rank, _ in build_data.TRENDS.values()}
    seasons = {key: "2026-27" for key in live}
    assert build_data.build_trends(live, seasons, "2026-27")["season"] == "2026-27"
    live.pop("drives_data")                                             # one table missing: never mix two seasons on a page
    assert build_data.build_trends(live, seasons, "2026-27")["season"] == "2025-26"


def test_a_failed_fetch_keeps_the_last_good_table():
    old, new = league([10, 11]), league([12, 13])
    table, season = fetch_data.keep_last_good(pd.DataFrame(), old, "2026-27", "2025-26")
    assert table is old and season == "2025-26"
    table, season = fetch_data.keep_last_good(new, old, "2026-27", "2025-26")
    assert table is new and season == "2026-27"
    assert fetch_data.keep_last_good(None, pd.DataFrame(), "2026-27", None)[1] is None


def test_players_only_have_seasons_since_their_draft():
    assert fetch_data.seasons_for_player("2025-26", ["2024-25", "2025-26", "2026-27"]) == ["2025-26", "2026-27"]


def test_whole_build_writes_every_file(tmp_path, monkeypatch):
    """build() end to end on a small pickle: every file is there, is strict JSON, and the logs reach it."""
    season = fetch_data.CURRENT_SEASON
    games = logs([20, 30, 10])
    games["WL"] = "W"
    row = career().iloc[[1]].assign(SEASON_ID=season)
    shots = pd.DataFrame([{"LOC_X": 0.0, "LOC_Y": 20.0, "EVENT_TYPE": "Made Shot", "SHOT_ZONE_BASIC": "Restricted Area", "SHOT_ZONE_AREA": "Center(C)", "SHOT_MADE_FLAG": 1, "SHOT_ATTEMPTED_FLAG": 1}])
    players = {k: {"career_basic": row, "career_advanced": pd.DataFrame(), f"game_logs_{fetch_data.season_key(season)}": games, "shot_charts": {season: shots}} for k in fetch_data.PLAYERS}
    pd.to_pickle({"players": players, "allstar_stats": league([70, 71]), "allstar_stats_26": league([3, 4]), "league_ft_stats": league([3, 4]), "fetched_at": "2026-12-25T16:24:05"}, tmp_path / "d.pkl")
    monkeypatch.setattr(build_data, "DATA_FILE", tmp_path / "d.pkl")
    monkeypatch.setattr(build_data, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(build_data, "resolve_headshots", lambda names: {})
    build_data.build()
    out = {f.stem: json.loads(f.read_text(), parse_constant=pytest.fail) for f in (tmp_path / "out").glob("*.json")}
    assert set(out) == set(fetch_data.PLAYERS) | {"meta", "shared", "zones"}
    deni = out["deni_avdija"]
    assert deni["career"][0]["GP"] == 3 and len(deni["game_logs"][season]) == 3 and len(deni["shot_charts"][season]["points"]) == 1
    assert set(out["shared"]) == {"allstar_bench", "allstar_race", "league_ft", "league_trends", "headshots"}
