"""
NBA season labels and dates. No third-party imports, so tests and tools can use it alone.
"""
from __future__ import annotations

from datetime import datetime

GAMES_IN_SEASON = 82
TIP_OFF = (10, 20)      # the regular season starts around 20 October


def get_current_season(today=None) -> str:
    """The current NBA season label, e.g. '2026-27'.

    The season tips off in October, so October to December belongs to year/(year+1) and
    January to September to (year-1)/year. The label moves on by itself every October."""
    d = today or datetime.now()
    start = d.year if d.month >= 10 else d.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def add_season(season: str, n: int) -> str:
    """Shift a season label by n years. add_season('2025-26', -1) -> '2024-25'."""
    start = int(season[:4]) + n
    return f"{start}-{str(start + 1)[-2:]}"


def season_key(season: str) -> str:
    """Pickle-key form of a season label. '2025-26' -> '2025_26'."""
    return season.replace("-", "_")


def season_start_date(season: str) -> datetime:
    """1 October of the starting year: a safe lower bound for a season's games."""
    return datetime(int(season[:4]), 10, 1)


def games_possible(season: str, today=None) -> int:
    """The most games a player can have played in `season` by `today`.

    Teams play 82 games in about 174 days, so one every two days plus a few is generous."""
    d = today or datetime.now()
    days = (datetime(d.year, d.month, d.day) - datetime(int(season[:4]), *TIP_OFF)).days
    return 0 if days < 0 else min(GAMES_IN_SEASON, days // 2 + 5)


def infer_season(games_played, assumed: str, today=None) -> str:
    """The season a league table really belongs to, for tables stored before their season was.

    When the league feed fails, the pickle keeps last season's table. A player with more games
    than the calendar allows gives that away: 80 games in December is last season. Use a stored
    label when there is one; this check cannot tell the two apart in the last weeks of a season."""
    top = max((int(g) for g in games_played if g == g and g is not None), default=0)
    return add_season(assumed, -1) if top > games_possible(assumed, today) else assumed
