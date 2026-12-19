"""Dec 19 2026: a guard ruled out tonight (0% to play) sat on the bench but the email still showed him as
'Best alternative: <him> (bench) into G', in a "DON'T: Swap <him> in for ..." line, and as 'Next game 7:00 PM'.
The user read that as the engine wanting to play an injured player. A ruled-out player is never an option."""
from tests import test_audit2_email as A


def _ctx(monkeypatch, tmp_path, out_pid):
    from model import distributions as dist
    real_get = dist.ModelBook.get

    def get(self, pid):
        m = real_get(self, pid)
        if pid == out_pid:
            m.p_play = 0.0
        return m
    monkeypatch.setattr(dist.ModelBook, "get", get)
    snap, ctx = A._analyse(monkeypatch, tmp_path)
    return snap, ctx


def _bench_pids(snap):
    starters = set(snap.matchup(10, snap.week)["starters"])
    return [p for p in snap.roster(10)["players"] if p not in starters]


def test_ruled_out_bench_player_is_never_shown_as_an_option(monkeypatch, tmp_path):
    from tests.test_locks import make_snap
    snap0 = make_snap()
    for pid in _bench_pids(snap0):
        snap, ctx = _ctx(monkeypatch, tmp_path, pid)
        name = snap.pname(pid)
        ba = (ctx.get("best_alternative") or {}).get("name")
        assert ba != name, f"ruled-out {pid} shown as best alternative"
        assert not any(d.startswith(f"Swap {name} in") for d in ctx.get("dont") or [])
        row = next((r for r in ctx["players"] if r["name"] == name and r["group"] == "BENCH"), None)
        if row and "Next game" in row["reason"]:
            # only allowed if his next game is not tonight (then he isn't ruled out for it)
            assert "Ruled out" not in row["reason"]
        monkeypatch.undo()


def test_helpers_flag_zero_percent_games():
    from types import SimpleNamespace as NS
    import main as M
    from data import news as nw
    g = NS(date="2026-12-19", started=False, opp="X", tip=None, game_id="g1")
    book = NS(get=lambda pid: NS(p_play=0.0, mu=20.0, sd=5.0, parts={}), opp_factor=lambda pid, opp: 1.0, news={}, proj={})
    orig = nw.game_model
    try:
        nw.game_model = lambda b, p, gm: (NS(p_play=0.0), 1.0)
        assert M._ruled_out(book, "p", g) is True
        nw.game_model = lambda b, p, gm: (NS(p_play=0.6), 1.0)
        assert M._ruled_out(book, "p", g) is False
    finally:
        nw.game_model = orig
