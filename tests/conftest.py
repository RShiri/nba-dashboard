"""Lets the tests run without the network packages: a missing nba_api becomes an empty stand-in.
No test here calls the NBA or ESPN."""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import nba_api  # noqa: F401
except ModuleNotFoundError:
    class _Anything(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {})

    for name in ("nba_api", "nba_api.stats", "nba_api.stats.endpoints", "nba_api.stats.static",
                 "nba_api.stats.static.players"):
        sys.modules[name] = _Anything(name)
    sys.modules["nba_api.stats.static"].players = sys.modules["nba_api.stats.static.players"]
