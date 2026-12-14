from types import SimpleNamespace

from launcher.app import cmd_sim
from launcher.config import load_config


def test_straight_route_catches():
    cfg = load_config()
    args = SimpleNamespace(detector=None, seed=7, route="go", trials=5, headless=True, auto=True, max_time=12.0)
    caught, total = cmd_sim(cfg, args)
    assert total == 5 and caught >= 3
