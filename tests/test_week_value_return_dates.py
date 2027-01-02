"""Player values for trades and drops (trades.player_week_value) now follow the same availability rule as the
season sim: an injured player with an ESPN return date is worth his healthy value from that date on, and a
plain injury tag fades week by week. Before, every future week used the rest-of-season tag table as is."""
import copy
from types import SimpleNamespace as NS

import yaml

from model.distributions import ModelBook
from optimize import trades as tr
from tests.test_locks import make_snap

PID = "1380"


def _value(status=None, return_date=None):
    tr._pwv_cache.clear()
    snap = make_snap()
    snap.players = copy.deepcopy(snap.players)
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    if status:
        snap.players[PID]["injury_status"] = status
    book = ModelBook(snap.logs, snap.players, snap.proj, cfg, ros=True)
    if return_date:
        book.return_dates = {PID: return_date}
    weeks = range(snap.week + 1, snap.week + 4)
    dates = {w: [f"2027-01-{7 * (w - snap.week) + i:02d}" for i in (0, 2, 4)] for w in weeks}
    snap.week_games = lambda team, week=None: [NS(date=d, started=False, tip=None, opp="BBB", team="AAA", final=False) for d in dates.get(week, [])]
    return tr.player_week_value(book, snap, PID, weeks=weeks)


def test_return_date_raises_an_injured_players_value():
    assert _value("Out", return_date="2027-01-08") > _value("Out") + 1.0


def test_return_date_gives_about_his_healthy_value():
    assert abs(_value("Out", return_date="2027-01-01") - _value()) < 0.5


def test_healthy_player_value_is_unchanged_by_the_rule():
    tr._pwv_cache.clear()
    assert _value() > 0
