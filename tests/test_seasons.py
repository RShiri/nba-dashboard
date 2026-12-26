"""Season labels and the check that tells last season's table from this one's."""
from datetime import datetime

import pytest

from seasons import add_season, games_possible, get_current_season, infer_season, season_key


@pytest.mark.parametrize("day, label", [
    (datetime(2026, 9, 30), "2025-26"), (datetime(2026, 10, 1), "2026-27"),
    (datetime(2026, 12, 31), "2026-27"), (datetime(2027, 1, 1), "2026-27"),
    (datetime(2027, 6, 30), "2026-27"), (datetime(2099, 11, 1), "2099-00"),
])
def test_season_rolls_over_in_october(day, label):
    assert get_current_season(day) == label


def test_add_season():
    assert add_season("2025-26", -1) == "2024-25"
    assert add_season("2025-26", 1) == "2026-27"
    assert add_season("1999-00", 1) == "2000-01"
    assert season_key("2026-27") == "2026_27"


def test_games_possible_follows_the_calendar():
    assert games_possible("2026-27", datetime(2026, 10, 10)) == 0
    assert 28 <= games_possible("2026-27", datetime(2026, 12, 23)) <= 40    # teams had played 28 to 31
    assert games_possible("2026-27", datetime(2027, 6, 1)) == 82


def test_last_seasons_table_is_recognised():
    december = datetime(2026, 12, 25)
    assert infer_season([61, 80, 36], "2026-27", december) == "2025-26"
    assert infer_season([28, 29, 25], "2026-27", december) == "2026-27"
    assert infer_season([], "2026-27", december) == "2026-27"
    assert infer_season([float("nan"), 70], "2026-27", december) == "2025-26"
