"""Season sim and injury return dates (open item from the Dec 29 roster-moves review).

The rest-of-season book fades every injury tag at the same rate and never brings back a player who has missed
3+ weeks, even when ESPN gives a return date. So an IR player due back in two weeks counted as gone for the
season, and playoff odds / trade values undercounted him. With a return date, a player's P(play) in a future
week is healthy for the games on or after that date and zero before it."""
import copy
from types import SimpleNamespace as NS

import yaml

from model.distributions import ModelBook
from optimize.season import _recovered
from tests.test_locks import make_snap

PID = "1380"


def _setup(return_date=None, recent=False):
    snap = make_snap()
    snap.players = copy.deepcopy(snap.players)       # make_snap shares the module's player table
    snap.logs = dict(snap.logs)
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    snap.players[PID]["injury_status"] = "Out"
    if not recent:                                   # long-term absence: no game in the last 3 weeks
        snap.logs[PID] = [g for g in snap.logs.get(PID, []) if g.date < "2026-01-01"]
    book = ModelBook(snap.logs, snap.players, snap.proj, cfg, ros=True)
    if return_date:
        book.return_dates = {PID: return_date}
    w1 = snap.week + 1
    sched = {w1: ["2026-12-07", "2026-12-09", "2026-12-11", "2026-12-13"],
             w1 + 1: ["2026-12-14", "2026-12-16", "2026-12-18"],
             w1 + 2: ["2026-12-21", "2026-12-23"]}
    snap.week_games = lambda team, week=None: [NS(date=d, started=False) for d in sched.get(week, [])]
    return snap, cfg, book, w1


def test_long_absence_without_return_date_stays_out():        # control: current behaviour kept
    snap, cfg, book, w1 = _setup()
    p0 = book.get(PID).p_play
    assert _recovered(book, snap, [PID], w1 + 2).get(PID).p_play == p0


def test_return_date_brings_a_long_absence_back():
    snap, cfg, book, w1 = _setup(return_date="2026-12-14")
    healthy = cfg["model"]["ros_play_prob"]["healthy"]
    assert _recovered(book, snap, [PID], w1).get(PID).p_play == 0.0            # whole week before his return
    assert abs(_recovered(book, snap, [PID], w1 + 1).get(PID).p_play - healthy) < 1e-9
    assert abs(_recovered(book, snap, [PID], w1 + 2).get(PID).p_play - healthy) < 1e-9


def test_return_mid_week_counts_the_games_after_it():
    snap, cfg, book, w1 = _setup(return_date="2026-12-10")
    healthy = cfg["model"]["ros_play_prob"]["healthy"]
    assert abs(_recovered(book, snap, [PID], w1).get(PID).p_play - healthy * 2 / 4) < 1e-9


def test_return_date_in_the_past_means_healthy_next_week():
    snap, cfg, book, w1 = _setup(return_date="2026-11-01", recent=True)
    healthy = cfg["model"]["ros_play_prob"]["healthy"]
    assert abs(_recovered(book, snap, [PID], w1).get(PID).p_play - healthy) < 1e-9
