"""Score spread calibration (Jan 2 2027 deep pass).

Each player's outcome shape is his own game-to-game ratios around his season mean. That leaves out the
uncertainty in the mean itself (form, minutes, role changes), so forecasts were too narrow: across 275
completed forecasts Dec 1 - Jan 1 the z-scores had SD 1.11 (0.97, 1.07, 1.20 over three windows), and
7.3% fell beyond |z| > 2 against 4.6% for a normal. model.ratio_spread widens each ratio's distance from 1."""
import copy

import numpy as np

from data.loader import GameLog
from model.distributions import ModelBook
from tests.test_locks import CFG


def _book(spread):
    cfg = copy.deepcopy(CFG)
    cfg["model"]["ratio_spread"] = spread
    rng = np.random.default_rng(3)
    xs = np.clip(rng.normal(30, 8, 30), 2, None)
    logs = {"9001": [GameLog("9001", f"2026-11-{i % 28 + 1:02d}", 5, "AAA", "BBB", float(x)) for i, x in enumerate(xs)]}
    players = {"9001": dict(first_name="Syn", last_name="Thetic", team="AAA", fantasy_positions=["SF"], position="SF")}
    return ModelBook(logs, players, {}, cfg)


def test_spread_one_keeps_the_players_own_shape():
    a, b = _book(1.0).get("9001"), _book(None).get("9001")
    assert np.allclose(a.R, b.R)


def test_spread_widens_the_outcome_sd_and_keeps_the_mean():
    base, wide = _book(1.0).get("9001"), _book(1.1).get("9001")
    assert abs(wide.R.mean() - 1) < 1e-9 and abs(wide.mu - base.mu) < 1e-9
    assert 1.08 < wide.R.std() / base.R.std() < 1.12
    assert (wide.R >= 0).all()


def test_config_sets_the_calibrated_spread():
    import yaml
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert 1.05 <= cfg["model"]["ratio_spread"] <= 1.15
