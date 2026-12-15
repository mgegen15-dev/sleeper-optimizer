"""A player who is ruled out tonight must never be put in tonight's lineup, and a doubtful/GTD player who is
moved in must come with a 'check before tip' line (Ty Jerome, Dec 8 2026). A later run catches a late scratch."""
from types import SimpleNamespace

import main as M
from tests.test_lineup_view import BASE_PLAYERS, BASE_SCHED, TONIGHT, CUR, build, ident_chains, run


class PBook:
    def __init__(self, mu=None, p=None):
        self.mu, self.p = mu or {}, p or {}

    def get(self, pid):
        return SimpleNamespace(mu=self.mu.get(pid, 20.0), p_play=self.p.get(pid, 0.97))


def _setup(p_bg, status=None, planned=True):
    # Sam Shoot (SG) has no game tonight; bench guard "bg" plays tonight.
    sched = dict(BASE_SCHED, T2=["2026-12-10"], T7=[TONIGHT])
    chains = ident_chains()
    chains[1] = [("bg", TONIGHT), ("sg", "2026-12-10")] if planned else [("sg", "2026-12-10")]
    snap, me, _, wdates = build(CUR, chains, sched=sched)
    if status:
        snap.players["bg"]["injury_status"] = status
    return snap, me, PBook(mu={"bg": 40.0}, p={"bg": p_bg}), wdates


def _names(out):
    return [r["player"] for r in out["lineup"]]


def test_planned_player_ruled_out_is_not_started():
    snap, me, book, wdates = _setup(0.0, status="Out", planned=True)
    out = run(snap, me, book, wdates)
    assert "Ben Benchguard" not in _names(out)
    assert not any("Benchguard" in m for m in out["moves"])
    assert "bg" not in out["moved_in"]


def test_free_shot_never_goes_to_out_player():
    snap, me, book, wdates = _setup(0.0, status="Out", planned=False)
    out = run(snap, me, book, wdates)
    assert "Ben Benchguard" not in _names(out)


def test_out_by_news_model_even_without_sleeper_tag():
    snap, me, book, wdates = _setup(0.0, status=None, planned=True)
    out = run(snap, me, book, wdates)
    assert "Ben Benchguard" not in _names(out)


def test_gtd_player_move_says_check_before_tip():
    snap, me, book, wdates = _setup(0.6, status="GTD", planned=True)
    out = run(snap, me, book, wdates)
    mv = [m for m in out["moves"] if "Benchguard" in m]
    assert mv and "check he's active" in mv[0] and "leave Sam Shoot in" in mv[0]
    assert "bg" in out["moved_in"]


def test_healthy_player_move_has_no_warning():
    snap, me, book, wdates = _setup(0.97, planned=True)
    out = run(snap, me, book, wdates)
    assert all("check he's active" not in m for m in out["moves"])


def test_late_scratch_triggers_one_correction():
    snap, me, book, wdates = _setup(0.6, status="GTD", planned=True)
    state = {"tonight_recs": {"date": TONIGHT, "pids": ["bg"]}}
    assert M.ruled_out_recs(snap, {}, state, items={}) == []          # still GTD: nothing to correct
    snap.players["bg"]["injury_status"] = "Out"
    hit = M.ruled_out_recs(snap, {}, state, items={})
    assert hit == [f"bg:{TONIGHT}"]
    state["status_alerts"] = hit
    assert M.ruled_out_recs(snap, {}, state, items={}) == []          # only once


def test_espn_out_triggers_correction():
    snap, me, book, wdates = _setup(0.6, status="GTD", planned=True)
    state = {"tonight_recs": {"date": TONIGHT, "pids": ["bg"]}}
    items = {"bg": SimpleNamespace(status="Out")}
    assert M.ruled_out_recs(snap, {}, state, items=items) == [f"bg:{TONIGHT}"]


def test_ruled_out_occupant_kept_as_placeholder_is_labelled_ruled_out():
    """SG occupant plays tonight but is ruled out and nobody else can play SG tonight: he stays in the slot as a
    placeholder, and the row must say he's ruled out, not 'no game tonight' (Dec 8 2026 review)."""
    chains = ident_chains()
    chains[1] = [("sg", TONIGHT)]
    snap, me, _, wdates = build(CUR, chains)
    snap.players["sg"]["injury_status"] = "Out"
    out = run(snap, me, PBook(p={"sg": 0.0}), wdates)
    row = out["lineup"][1]
    assert row["player"] == "Sam Shoot"
    assert "ruled out" in row["note"] and "no game tonight" not in row["note"]
    assert not any("Sam Shoot" in m for m in out["moves"])


def test_out_but_still_projected_is_not_a_late_scratch():
    """A player started on a 'listed Out but still projected' coin flip already carries a check-before-tip line;
    the correction email fires only once his projection is gone too (Dec 15 2026)."""
    snap, me, book, wdates = _setup(0.6, status="Out", planned=True)
    state = {"tonight_recs": {"date": TONIGHT, "pids": ["bg"], "conflicts": ["bg"]}}
    snap.proj = {"bg": {TONIGHT: 24.0}}
    assert M.ruled_out_recs(snap, {}, state, items={}) == []
    assert M.ruled_out_recs(snap, {}, state, items={"bg": SimpleNamespace(status="Out")}) == [f"bg:{TONIGHT}"]  # ESPN Out
    no_flag = {"tonight_recs": {"date": TONIGHT, "pids": ["bg"]}}        # healthy at send, Out now, proj lagging
    assert M.ruled_out_recs(snap, {}, no_flag, items={}) == [f"bg:{TONIGHT}"]
    snap.proj = {"bg": {TONIGHT: 0.0}}
    assert M.ruled_out_recs(snap, {}, state, items={}) == [f"bg:{TONIGHT}"]
