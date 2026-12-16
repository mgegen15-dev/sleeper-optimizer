"""F2: the status-change correction only watches players the last email MOVED IN. A starter the email told the
owner to keep in (GTD at send) who is then ruled out gets no correction; neither does a player who was benched
as Out and is then cleared (Powell, Dec 14)."""
import inspect
from types import SimpleNamespace

import main as M
from tests.test_lineup_view import TONIGHT, CUR, build, ident_chains, run
from tests.test_ruled_out import PBook, _setup


def recs_of(snap, out, book=None):
    f = getattr(M, "tonight_recs", None)
    if f:
        return f(snap, out, book, 10)
    # as shipped (main.py:269)
    assert 'pids=list(tl.get("moved_in") or [])' in inspect.getsource(M.analyse)
    return dict(date=out["lineup_date"], pids=list(out.get("moved_in") or []), conflicts=list(out.get("conflicts") or []))


def test_kept_starter_ruled_out_after_the_email_is_corrected():
    snap, me, _, wdates = build(CUR, ident_chains())          # everyone plays tonight and stays put
    snap.players["sg"]["injury_status"] = "GTD"
    out = run(snap, me, PBook(p={"sg": 0.6}), wdates)
    assert "Sam Shoot" in [r["player"] for r in out["lineup"]] and "sg" not in out["moved_in"]
    state = {"tonight_recs": recs_of(snap, out)}
    assert M.ruled_out_recs(snap, {}, state, items={}) == []
    snap.players["sg"]["injury_status"] = "Out"             # 11:55 AM: ruled out
    assert M.ruled_out_recs(snap, {}, state, items={}) == [f"sg:{TONIGHT}"]


def test_benched_out_player_who_is_cleared_triggers_a_correction():
    snap, me, book, wdates = _setup(0.0, status="Out", planned=True)     # bench guard listed Out at send: not started
    out = run(snap, me, book, wdates)
    assert "bg" not in out["moved_in"]
    state = {"tonight_recs": recs_of(snap, out, book)}
    f = getattr(M, "cleared_recs", None)
    assert f is not None, "no upgrade (Out -> playing) trigger exists"
    assert f(snap, {}, state, items={}) == []
    snap.players["bg"]["injury_status"] = None               # cleared before tip
    assert f(snap, {}, state, items={}) == [f"bg:{TONIGHT}:up"]
    assert f(snap, {}, state, items={"bg": SimpleNamespace(status="Out")}) == []    # ESPN still says Out
    state["status_alerts"] = [f"bg:{TONIGHT}:up"]
    assert f(snap, {}, state, items={}) == []                # once
