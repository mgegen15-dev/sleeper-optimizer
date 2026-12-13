import yaml

import main as M
from model.distributions import ModelBook
from optimize import alternatives as alt
from optimize.montecarlo import Draws, solve_team
from tests.test_locks import make_snap

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
CFG["locks"]["ineligible"] = {}


def test_why_not_pull_for_each_open_starter():
    snap = make_snap(jerome=12.0)
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    dr = Draws(book, 4000, 5)
    opp = solve_team(snap, 8, book, dr)
    me = solve_team(snap, 10, book, dr, vs=opp.totals)
    w = alt.why_not_pull(snap, CFG, book, me, opp.totals, dr)
    lock_now = {d.pid for d in me.decisions if d.choice == "lock"}
    open_pids = {s.pid for s in me.states if s.pid and not s.locked and s.index not in me.inputs["frozen"]
                 and s.pid not in lock_now and (s.x is not None or s.in_progress is not None)}
    assert open_pids and set(w) == open_pids
    # a starter with no score who isn't playing gets no "why not pull" at all: sitting him is free (Dec 12 2026)
    assert all(s.pid not in w for s in me.states if s.pid and s.x is None and s.in_progress is None)
    for v in w.values():
        assert "keep_minus_pull" in v and v["se"] >= 0
    txt = M.why_not_pull_text("Payton Pritchard", dict(current=18.0, in_progress=True, keep_minus_pull=0.05, se=0.002,
                                                       replacement=dict(name="Derik Queen", tip="5:00 PM", e=25.0)),
                              fa=dict(name="Charles Bassey", tip="7:30 PM", keep_minus=0.03, se=0.002))
    assert txt.startswith("Why not pull him? pulling Pritchard throws away his 18.0 (live)")
    # one number only: vs the closest alternative (Bassey: keep +3.0) - not Queen's +5.0
    assert "the best alternative is picking up Charles Bassey (7:30 PM)" in txt and "+3.0 ± 0.2pp" in txt
    assert txt.count("pp") == 1
    nobody = M.why_not_pull_text("Payton Pritchard", dict(current=24.5, in_progress=True, keep_minus_pull=0.33, se=0.002,
                                                          replacement=None))
    assert "if you bench him with no one to replace him, you lose 33.0" in nobody


def test_live_game_draws_start_from_current_points():
    from data.loader import Game
    snap = make_snap()
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    g = Game("x", "2026-11-27", 6, "MIA", "XXX", True, started=True, final=False, remaining=0.25)
    d = Draws(book, 2000, 1, live={"1380": 40.0}).get("1380", g)
    assert d.min() >= 40.0 and d.mean() < 40.0 + 0.4 * book.get("1380").mu


def test_pull_keeps_later_games_and_forfeits_only_now():
    """Dec 13 2026 (Fable open item): pulling a starter used to delete him from the whole week, so
    'why not pull' over-stated the cost of benching a player who still plays again later. Benching forfeits
    his current score and the game in progress, nothing else: he can re-enter for his later games."""
    from types import SimpleNamespace as NS
    g0 = NS(date="2026-12-12", started=True)    # his game in progress tonight
    g1 = NS(date="2026-12-14", started=False)   # and one later this week
    o1 = NS(date="2026-12-13", started=False)
    pid = "p1"
    inp = dict(pool=["p1", "p2"], games={"p1": [g0, g1], "p2": [o1]}, pinned={("p1", g0.date): 0, ("p2", o1.date): 1},
               options={0: ("p1", 20.0)})
    out = alt._pulled(inp, pid)
    assert pid in out["pool"]
    assert g0 not in out["games"][pid] and g1 in out["games"][pid]
    assert not any(k[0] == pid for k in out["pinned"]) and out["pinned"][("p2", o1.date)] == 1
    assert inp["games"][pid] == [g0, g1] and ("p1", g0.date) in inp["pinned"]       # input untouched
    assert out["games"]["p2"] == [o1]
