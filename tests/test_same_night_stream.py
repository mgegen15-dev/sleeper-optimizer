"""Same-night streaming in one slot (Dec 29 2026): a player whose game is final before the slot's late player tips
starts first; lock him if he beats the bar, otherwise swap the late player in. Synthetic players only."""
from optimize.lineup import plan_week, without_swap, with_swap, SWAP_MIN_GAIN
from optimize.montecarlo import Draws, simulate_plan
from tests.test_planner_audit import Book, G, M, R

TUE, THU = "2026-12-08", "2026-12-10"


def _setup(e_mu=35, e_hh=18, l_hh=21):
    book = Book({"L": M("L", 40), "E": M("E", e_mu)})
    games = {"L": [G(TUE, l_hh), G(THU, 19)], "E": [G(TUE, e_hh)]}
    pos = {"L": ["SG"], "E": ["SG"]}
    return book, games, pos


def test_early_player_streams_before_late_player():
    book, games, pos = _setup()
    plan = plan_week(book, ["SG"], ["L", "E"], games, pos, current={"L": 0})
    w = next(w for w in plan.swaps if w.applied)
    assert (w.early, w.late, w.date) == ("E", "L", TUE)
    assert plan.day_assign[TUE][0] == "E", "the early player is who sits in the slot at tip"
    tue = [st for st in plan.slots[0].seq if st.game.date == TUE]
    assert [st.pid for st in tue] == ["E", "L"] and tue[0].game.tip < tue[1].game.tip
    assert tue[0].threshold == w.bar and w.bar > 40, "lock him only above what the late player and Thursday are worth"
    dr = Draws(book, 40000, 7)
    gain_sim = simulate_plan(plan, dr).mean() - simulate_plan(without_swap(plan, w), dr).mean()
    assert gain_sim > SWAP_MIN_GAIN and abs(gain_sim - w.gain) < 0.5


def test_overlapping_games_cannot_stream():
    book, games, pos = _setup(e_hh=20, l_hh=21)          # early game isn't final by the 9 PM tip
    plan = plan_week(book, ["SG"], ["L", "E"], games, pos)
    assert not [w for w in plan.swaps if w.date == TUE]


def test_tiny_gain_is_priced_but_not_applied():
    book, games, pos = _setup(e_mu=8)
    plan = plan_week(book, ["SG"], ["L", "E"], games, pos)
    assert not [w for w in plan.swaps if w.applied]
    tue = [st.pid for st in plan.slots[0].seq if st.game.date == TUE]
    assert len(tue) == 1


def test_with_swap_prices_a_shown_option():
    book, games, pos = _setup(e_mu=20)
    plan = plan_week(book, ["SG"], ["L", "E"], games, pos)
    for w in plan.swaps:
        p2 = with_swap(plan, w) if not w.applied else without_swap(plan, w)
        assert len(p2.slots[0].seq) != len(plan.slots[0].seq)


# ------------------------------------------------------------------------------------------- end to end (email)
def _stream_snap():
    from tests import test_score_crosscheck as X
    snap = X.make_snap(sleeper_pts=(0.0, 0.0))
    snap.team_games["TD"] = X.games("TD", [("2026-11-27", 17, False, False)])   # early game, final by ~7:30 PM
    snap.team_games["TC"] = X.games("TC", [("2026-11-27", 21, False, False)])   # late game, 9 PM
    snap.league["roster_positions"] = ["UTIL", "BN", "BN", "BN", "BN"]
    m = snap.matchups[6][0]
    m.update(starters=["a1"], starters_points=[0.0], points=0.0)
    o = snap.matchups[6][1]
    o.update(starters=["o1"], starters_points=[0.0])
    for pid in ("a3", "a4"):
        for lg in snap.logs[pid]:
            lg.fp = (44.0 if pid == "a4" else 50.0) + ((int(lg.date[-2:]) * 7) % 11 - 5) * 5.0
    return snap


def test_email_shows_tonights_stream(monkeypatch, tmp_path):
    import copy as _c
    from data import news as nw
    from tests import test_score_crosscheck as X
    import main as Mn
    from report import email as em
    monkeypatch.setattr(nw, "apply", lambda *a, **k: [])
    cfg = _c.deepcopy(X.CFG)
    cfg["cache_dir"] = str(tmp_path)
    snap = _stream_snap()
    snap.offline = True
    ctx, me = Mn.analyse(snap, cfg, "postgame", {}, {})
    tn = [c for c in ctx["streams"]]
    assert tn, "a same-night pair in one slot must be priced"
    c = tn[0]
    assert {c["early"], c["late"]} == {"Dov Depth", "Cal Comer"} and c["early"] == "Dov Depth"
    body = em.text(ctx)
    assert c["text"][:40].lower() in body.lower(), "the stream instruction is in the email"
    if c["applied"]:
        assert "Comer 9:00 PM" in body, "tonight's lineup row names the late player after the early one"
    if c["applied"]:
        row = next(r for r in ctx["players"] if r["name"] == "Cal Comer")
        assert "after Dov Depth's game" in row["reason"]


def test_stream_that_can_never_pay_is_still_listed():
    from tests.test_planner_audit import M as Mk
    book, games, pos = _setup()
    book.m["E"] = Mk("E", 10, r=[0.5, 1.0, 1.5])         # tops out at 15, far under the late player's bar
    plan = plan_week(book, ["SG"], ["L", "E"], games, pos)
    w = next(w for w in plan.swaps if w.date == TUE)
    assert not w.applied and abs(w.gain) < 1e-9, "priced and shown (never overlooked), not applied"


def test_late_player_can_move_to_another_slot_when_the_early_one_is_locked():
    """Dec 29 2026 recheck: with the early player locked, the late player can still take another slot whose early
    player is done (his score dropped). That lowers the early player's lock bar and adds value."""
    book = Book({"L": M("L", 40), "E": M("E", 30), "T": M("T", 22), "U": M("U", 25)})
    games = {"L": [G(TUE, 21)], "E": [G(TUE, 18)], "T": [G(TUE, 18)], "U": [G(THU, 19)]}   # no later L game: spill only
    pos = {"L": ["SG"], "E": ["SG"], "T": ["SG"], "U": ["SG"]}
    plan = plan_week(book, ["SG", "UTIL"], ["L", "E", "T", "U"], games, pos)
    w = next(w for w in plan.swaps if w.date == TUE and w.late == "L")
    assert w.spill is not None and plan.slots[w.spill["t"]].seq[0].pid in ("T", "E")
    one_slot = _restop_bar(book, plan, w)
    assert w.bar < one_slot - 1.0, "the lock bar drops by what the late player can still earn elsewhere"
    dr = Draws(book, 60000, 11)
    on = with_swap(plan, w) if not w.applied else plan
    off = without_swap(on, next(x for x in on.swaps if x.applied and x.late == "L"))
    gain_sim = simulate_plan(on, dr).mean() - simulate_plan(off, dr).mean()
    assert abs(gain_sim - w.gain) < 0.4 and gain_sim > 0


def _restop_bar(book, plan, w):
    from optimize.lineup import _restop
    return _restop(book, w.slot_index, w.steps[1:], plan.slots)[0]


def test_seats_swap_so_the_late_player_has_a_slot_to_go_to():
    """UTIL's tonight player tips at 7 PM (not done by the 9 PM tip); F's tips at 6 PM and fits UTIL. Swapping the
    two seats tonight gives the late player a slot if the early SG player is locked (Dec 29 recheck)."""
    from optimize.lineup import Plan, SlotPlan, Step, _restop, _same_night_streams
    book = Book({"L": M("L", 40), "E": M("E", 30, r=list(R * 1.4)), "T7": M("T7", 24), "T6": M("T6", 22),
                 "U": M("U", 25), "V": M("V", 25)})
    g = {"L": [G(TUE, 21)], "E": [G(TUE, 18)], "T7": [G(TUE, 19)], "T6": [G(TUE, 18)],
         "U": [G(THU, 19)], "V": [G(THU, 19)]}
    pos = {"L": ["SG"], "E": ["SG"], "T7": ["PF"], "T6": ["PF"], "U": ["SG"], "V": ["PF"]}
    names = ["SG", "UTIL", "F"]
    seqs = [[Step("L", g["L"][0], None)],
            [Step("T7", g["T7"][0], None), Step("U", g["U"][0], None)],
            [Step("T6", g["T6"][0], None), Step("V", g["V"][0], None)]]
    slots = [SlotPlan(k, n, seq=q) for k, (n, q) in enumerate(zip(names, seqs))]
    for sp in slots:
        sp.value, sp.seq = _restop(book, sp.index, sp.seq, slots)
    plan = Plan(slots, sum(sp.value for sp in slots), {TUE: {0: "L", 1: "T7", 2: "T6"}, THU: {0: "L", 1: "U", 2: "V"}})
    _same_night_streams(plan, book, names, list(g), g, pos, {}, {})
    w = next(w for w in plan.swaps if w.date == TUE and w.late == "L" and w.early == "E")
    assert w.spill and w.spill.get("reseat"), "the late player gets a slot by swapping tonight's seats"
    assert plan.slots[w.spill["t"]].slot == "UTIL" and w.spill["T"] == "T6"
    dr = Draws(book, 60000, 5)
    on = with_swap(plan, w) if not w.applied else plan
    off = without_swap(on, next(x for x in on.swaps if x.applied and x.late == "L"))
    gain_sim = simulate_plan(on, dr).mean() - simulate_plan(off, dr).mean()
    assert abs(gain_sim - w.gain) < 0.4


def test_locking_the_early_player_frees_the_late_players_later_games():
    """Dec 29 2026 trace: once the early SG player is locked, the late player's later games are free for UTIL.
    The engine priced the lock as if they were lost (bar 51.9; a full re-plan gave ~47.5). Synthetic players."""
    book = Book({"L": M("L", 40), "E": M("E", 30, r=list(R * 1.4)), "T": M("T", 24), "U": M("U", 15)})
    games = {"L": [G(TUE, 21), G(THU, 19)], "E": [G(TUE, 18)], "T": [G(TUE, 19)], "U": [G(THU, 19)]}
    pos = {"L": ["SG"], "E": ["SG"], "T": ["PF"], "U": ["PF"]}
    plan = plan_week(book, ["SG", "UTIL"], ["L", "E", "T", "U"], games, pos, pinned={("T", TUE): 1})
    w = next(w for w in plan.swaps if w.date == TUE and w.early == "E" and w.late == "L")
    assert w.spill is None, "UTIL's tonight player is still playing at 9 PM: no slot for L tonight"
    assert w.freed and w.freed["F"] > 1.0, "L's Thursday game can replace U in UTIL once SG is locked"
    assert w.freed["F"] < 25 - 15, "only worth it on nights when T doesn't lock UTIL first"
    one_slot = _restop_bar(book, plan, w)
    assert abs((one_slot - w.bar) - w.freed["F"]) < 1e-6, "the bar drops by exactly what the freed games add"
    dr = Draws(book, 60000, 11)
    on = with_swap(plan, w) if not w.applied else plan
    off = without_swap(on, next(x for x in on.swaps if x.applied and x.late == "L"))
    gain_sim = simulate_plan(on, dr).mean() - simulate_plan(off, dr).mean()
    assert abs(gain_sim - w.gain) < 0.4 and gain_sim > 0, (gain_sim, w.gain)


def test_email_says_where_the_freed_games_go():
    """The stream line names where the late player's later games go if the early one is locked (Dec 30 2026)."""
    from types import SimpleNamespace
    import main as Mn
    book = Book({"L": M("L", 40), "E": M("E", 30, r=list(R * 1.4)), "T": M("T", 24), "U": M("U", 15)})
    games = {"L": [G(TUE, 21), G(THU, 19)], "E": [G(TUE, 18)], "T": [G(TUE, 19)], "U": [G(THU, 19)]}
    pos = {"L": ["SG"], "E": ["SG"], "T": ["PF"], "U": ["PF"]}
    plan = plan_week(book, ["SG", "UTIL"], ["L", "E", "T", "U"], games, pos, pinned={("T", TUE): 1})
    dr = Draws(book, 4000, 3)
    me = SimpleNamespace(plan=plan, totals=simulate_plan(plan, dr))
    snap = SimpleNamespace(pname=lambda p: {"L": "Late Guy", "E": "Early Guy", "T": "Tee Guy", "U": "You Guy"}[p])
    rows = Mn.same_night_streams(snap, me, dr, simulate_plan(plan, dr) * 0 + 40.0, TUE, book=book)
    row = next(r for r in rows if r["early"] == "Early Guy")
    assert "later games still count elsewhere: Late Guy (" in row["text"] and ") at UTIL" in row["text"], row["text"]
