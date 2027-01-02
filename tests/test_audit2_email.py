"""Dec 16 2026 Fable audit of email content: each test reproduced a defect on c12d6db."""
import copy
import os


import pytest
import yaml

import main as M
from optimize import consistency as cons
from optimize import selfcheck as sc
from report import email as em
from tests import test_lineup_view as T
from tests.test_email import BASE
from tests.test_locks import make_snap

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(M.__file__), "config.yaml"), encoding="utf-8"))
CFG["locks"]["ineligible"] = {}
CFG["sims"]["n_week"] = 3000
CFG["model"]["ratio_spread"] = 1.0      # these fixtures were built on the pre-Jan 2 shape; they test wording, not spread


def _analyse(monkeypatch, tmp_path, jerome=38.0, mode="postgame"):
    from data import news as nw
    monkeypatch.setattr(nw, "apply", lambda *a, **k: [])          # no network
    cfg = copy.deepcopy(CFG)
    cfg["cache_dir"] = str(tmp_path)
    snap = make_snap(jerome=jerome)
    snap.offline = True
    ctx, me = M.analyse(snap, cfg, mode, {}, {})
    return snap, ctx


# F1 ---------------------------------------------------------------------------------------------
def test_f1_row_never_claims_nobody_else_can_use_slot_when_bench_players_play_tonight(monkeypatch, tmp_path):
    """Jerome (UTIL, 38.0 counting) stays in tonight. Cameron Johnson and Keldon Johnson (bench) both tip at
    8:00 PM tonight and are UTIL-eligible - the same email lists Cameron as 'Best alternative ... into UTIL'."""
    _, ctx = _analyse(monkeypatch, tmp_path)
    txt = em.text(ctx)
    assert "Best alternative: Cameron Johnson (bench) into UTIL" in txt      # he CAN use it
    assert "nobody else can use it" not in txt
    assert "nobody can replace him in time" not in txt


# F2 ---------------------------------------------------------------------------------------------
def _displaced_live_starter():
    players = dict(T.BASE_PLAYERS)
    players["s2"] = ("Stu", "Sub", "T9", ["SF"])
    sched = dict(T.BASE_SCHED)
    sched["T9"] = [T.TONIGHT]
    chains = T.ident_chains()
    chains[3] = [("s2", T.TONIGHT)]
    snap, me, book, wd = T.build(T.CUR, chains, players=players, sched=sched, bench=("edey", "bg", "s2"),
                                 started=(("T4", T.TONIGHT),))
    me.states[3].in_progress = snap.week_games("T4")[0]              # Sid Small's game has tipped, not final
    out = T.run(snap, me, book, wd)
    snap.opponent_rid = lambda rid: 8
    snap.api_locks = None
    snap.live_points = {"sf": 0.0}                                   # loader seeds 0.0 for a game that just tipped
    ctx = dict(lineup=out["lineup"])
    ctx.update(M.build_view(snap, dict(roster_id=10, sims=dict(n_week=1000)), "postgame", me, book, [], out["moves"],
                            out["tonight"] | out["used"], out["lineup_date"], out["plays_on"], ctx))
    cons.reconcile(ctx)
    return ctx


def test_f2_no_score_to_lose_is_not_asserted_for_a_starter_whose_game_is_in_progress():
    ctx = _displaced_live_starter()
    card = next(c["text"] for c in ctx["move_cards"] if "Sid Small" in c["text"])
    row = next(r for r in ctx["players"] if r["name"] == "Sid Small")
    assert "no score to lose" not in card, card
    assert "no score to lose" not in row["reason"], row["reason"]
    assert "in progress" in card and "in progress" in row["reason"]


# F3 ---------------------------------------------------------------------------------------------
def test_f3_proof_line_for_unlockable_bench_call_names_the_call_and_prices_every_option():
    r = dict(call="ride", bar=None, x=20.0, pwin=0.612, runner="hold", runner_pwin=0.608, diff=0.004, se=0.004, tie=True,
             games=[], all_pwin={"hold": 0.608, "ride": 0.612}, bench_fill="Silva Sat", sleeper=None, overturned=False)
    line = sc.proof_line(r, "2026-12-16")
    assert "ride 61.2%" not in line, line                  # the call is BENCH ("ride" is the engine's internal name)
    assert "keep him in 60.8%" in line and "bench him and play Silva Sat 61.2%" in line, line
    assert "tie" in line, line


# F4 ---------------------------------------------------------------------------------------------
def test_f4_failed_or_tripped_guards_are_disclosed_in_the_email(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(cons, "reconcile", boom)
    snap, ctx = _analyse(monkeypatch, tmp_path)
    assert any("Consistency check failed" in f for f in snap.failures)
    assert "Consistency check failed" in em.text(ctx)
    assert "Consistency check failed" in em.html(ctx)


def test_f4b_why_not_pull_failure_is_disclosed(monkeypatch, tmp_path):
    from optimize import alternatives as alt

    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(alt, "why_not_pull", boom)
    _, ctx = _analyse(monkeypatch, tmp_path)
    assert "'Why not pull' check failed" in em.text(ctx)


# F5 ---------------------------------------------------------------------------------------------
def test_f5_html_carries_the_same_waiver_facts_as_plain_text():
    w = dict(add="Klay Thompson", drop="Nic Claxton", bid=7, waivers=True, claim_deadline="11:59 PM", p_claim=0.62,
             dpwin=0.04, dplayoff=0.02, exp_dplayoff=0.012, budget_left=40, recommend=True)
    w2 = dict(add="Isaiah Joe", drop="Nic Claxton", bid=0, waivers=False, until="6:30 PM", dpwin=0.04, dplayoff=0.02, recommend=True)
    combo = dict(combo=True, add="A (claim) + B (now)", drop="X", drop2="Y", claim="A", instant="B", bid=3, p_claim=0.5,
                 dpwin=0.01, dplayoff=0.01, exp_dpwin=0.01, exp_dplayoff=0.01, waivers=True, recommend=False)
    ctx = dict(BASE, waivers=[w, w2, combo],
               conditional=[dict(player="P Q", replaces="R S", slot="SF", gain=0.012, se=0.011, before="7:00 PM")])
    txt, h = em.text(ctx), em.html(ctx)
    for fact in ("submit by 11:59 PM", "62% to win it", "until his 6:30 PM tip", "FAAB left $40", "Combo: claim A", "± 1.1pp"):
        assert fact in txt, fact
        assert fact in h, f"HTML email omits {fact!r}"


# F6 ---------------------------------------------------------------------------------------------
def test_f6_pickup_card_is_not_contradicted_by_the_waivers_section():
    considered = [dict(slot="SF", slot_index=3, occupant="Norman Powell", occupant_plays_tonight=True, moved=False,
                       pick=dict(pid="p", name="Norman Powell", source="keep", drop=None, pwin=0.60),
                       runners_up=[dict(pid="k", name="Klay Thompson", source="FA", drop="Nic Claxton", pwin=0.64, delta=0.04,
                                        se=0.005, tie=False, until="6:30 PM")],
                       best_alternative=None)]
    ctx = dict(BASE, waivers=[], move_cards=[])
    M.attach_alternatives(ctx, considered, None)
    txt = em.text(ctx)
    assert "Pick up Klay Thompson" in txt
    assert "No moves. Best available adds are below the bar." not in txt, "LINEUP MOVES says add Klay; WAIVERS says no moves"
    assert "No moves. Best available adds are below the bar." not in em.html(ctx)


# F7 ---------------------------------------------------------------------------------------------
def test_f7_guard_flags_a_card_that_says_start_someone_the_lineup_does_not_start():
    lineup = [dict(slot="SF", player="P.J. Washington", was="Norman Powell", game="vs MIA", tip="7:00PM", lock="28.0", note="")]
    tb = ("Statistical tie with Tristan da Silva (69.4% vs 69.4%); he projects higher tonight (24.1 vs 22.0), "
          "so start Tristan da Silva instead.")       # exact format of optimize/alternatives.py tiebreak
    card = dict(text="Move P.J. Washington into SF, Norman Powell to bench (forfeits his 38.0)", dpwin=0.01,
                also_text="Also considered: ... " + tb, tiebreak=tb)
    ctx = dict(lineup=lineup, players=[], move_cards=[card], do_now=[], assumptions=[])
    cons.reconcile(ctx)
    assert cons.contradictions(ctx), "card orders 'start Tristan da Silva instead' but the lineup starts Washington; guard is silent"


def test_f7b_tiebreak_wording_does_not_issue_a_second_order():
    import inspect
    from optimize import alternatives as alt
    assert "instead." not in inspect.getsource(alt.evaluate)
