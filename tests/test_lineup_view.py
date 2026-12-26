"""Regression tests for the "tonight's lineup" block (main.build_tonight_lineup + main.reseat_chains).

Fakes: a tiny snapshot (players / week_games / pname / roster), a TeamWeek-like `me` whose plan is built from
explicit per-slot chains, and a book whose .get(pid).mu ranks free-shot candidates.
"""
import re
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import main as M
from data.loader import Game
from optimize.lineup import Plan, SlotPlan, Step
from optimize.lock import SlotState, eligible

TZ = ZoneInfo("America/Chicago")
TONIGHT, TOMORROW, LATER = "2026-12-07", "2026-12-08", "2026-12-10"
SLOTS = ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]


def _game(team, date, hh=19, started=False):
    return Game(f"{team}-{date}", date, 8, team, "OPP", True, tip=datetime.fromisoformat(f"{date}T{hh:02d}:00").replace(tzinfo=TZ),
                started=started, final=False)


# pid: (first, last, team, positions)
BASE_PLAYERS = {
    "pg": ("Pat", "Point", "T1", ["PG"]),
    "sg": ("Sam", "Shoot", "T2", ["SG"]),
    "gg": ("Gus", "Guard", "T3", ["PG", "SG"]),
    "sf": ("Sid", "Small", "T4", ["SF"]),
    "pf": ("Pip", "Power", "T5", ["PF"]),
    "bam": ("Bam", "Adebayo", "MIA", ["C", "PF"]),
    "cc": ("Cal", "Center", "T6", ["C"]),
    "queen": ("Derik", "Queen", "NOP", ["PF", "C"]),
    "clax": ("Nic", "Claxton", "BKN", ["C"]),
    "edey": ("Zach", "Edey", "MEM", ["C"]),         # no game tonight
    "bg": ("Ben", "Benchguard", "T7", ["PG", "SG"]),  # bench, plays tonight
    "ir": ("Ian", "Injured", "T8", ["SF"]),
}
# team -> dates it plays this week
BASE_SCHED = {"T1": [TONIGHT], "T2": [TONIGHT], "T3": [TONIGHT], "T4": [TONIGHT], "T5": [TONIGHT],
              "MIA": [TONIGHT], "T6": [TONIGHT], "NOP": [TONIGHT], "BKN": [TONIGHT], "MEM": [TOMORROW],
              "T7": [TOMORROW], "T8": [TONIGHT]}


class FakeSnap:
    def __init__(self, players, sched, roster, reserve, started=()):
        self.now = datetime.fromisoformat(f"{TONIGHT}T12:00").replace(tzinfo=TZ)
        self.week = 8
        self.players = {p: dict(first_name=f, last_name=l, team=t, fantasy_positions=pos) for p, (f, l, t, pos) in players.items()}
        self.team_games = {t: [_game(t, d, started=(t, d) in started) for d in ds] for t, ds in sched.items()}
        self._roster = dict(roster_id=10, players=list(roster), reserve=list(reserve))

    def week_games(self, team, week=None):
        return list(self.team_games.get(team, []))

    def pname(self, pid):
        p = self.players.get(pid, {})
        return f"{p.get('first_name', '')} {p.get('last_name', '')}".strip() or pid

    def roster(self, rid):
        return self._roster


class FakeBook:
    def __init__(self, mu):
        self.mu = mu

    def get(self, pid):
        return SimpleNamespace(mu=self.mu.get(pid, 20.0))


def build(current, chains, *, players=None, sched=None, bench=("edey", "bg"), reserve=("ir",), states_extra=None,
          frozen=None, keep=None, mu=None, started=()):
    """current: 9 pids (Sleeper lineup now). chains: 9 lists of (pid, date) = planner chain per slot index.
    states_extra: {idx: dict(x=..., locked=...)}. frozen: {idx: value}. keep: {idx: (pid, value)}."""
    players = players or BASE_PLAYERS
    sched = sched or BASE_SCHED
    roster = [p for p in current if p] + list(bench) + list(reserve)
    snap = FakeSnap(players, sched, roster, reserve, started=started)
    states, slots, day_assign = [], [], {}
    for i, (slot, pid) in enumerate(zip(SLOTS, current)):
        st = SlotState(i, slot, pid)
        for k, v in (states_extra or {}).get(i, {}).items():
            setattr(st, k, v)
        states.append(st)
        sp = SlotPlan(i, slot, value=30.0)
        if frozen and i in frozen:
            sp.frozen = frozen[i]
        elif keep and i in keep:
            sp.keep, sp.option_pid, sp.option = True, keep[i][0], keep[i][1]
        else:
            seq = []
            for n, (p, d) in enumerate(chains[i]):
                g = next(g for g in snap.week_games(snap.players[p]["team"]) if g.date == d)
                seq.append(Step(p, g, None if n == len(chains[i]) - 1 else 25.0))
                day_assign.setdefault(d, {})[i] = p
            sp.seq = seq
        slots.append(sp)
    me = SimpleNamespace(plan=Plan(slots, 0.0, day_assign), states=states, decisions=[])
    book = FakeBook(mu or {})
    wdates = {d for ds in sched.values() for d in ds}
    return snap, me, book, wdates


def run(snap, me, book, wdates):
    return M.build_tonight_lineup(snap, me, book, 10, wdates)


# The "everyone plays tonight and stays put" lineup, and its identity chains.
CUR = ["pg", "sg", "gg", "sf", "pf", "bam", "cc", "queen", "clax"]


def ident_chains(cur=CUR):
    return [[(p, BASE_SCHED[BASE_PLAYERS[p][2]][0])] for p in cur]


def name(pid):
    f, l = BASE_PLAYERS[pid][:2]
    return f"{f} {l}"


def check_invariants(snap, me, out):
    """Cases 6 & 7 for any scenario."""
    lineup, moves = out["lineup"], out["moves"]
    shown = [r["player"] for r in lineup if r["player"] not in ("—", "any player w/o game tonight")]
    assert len(shown) == len(set(shown)), f"player in two slots: {shown}"
    roster = [snap.pname(p) for p in snap.roster(10)["players"]]
    ir = {snap.pname(p) for p in snap.roster(10)["reserve"]}
    expect_bench = [n for n in roster if n not in set(shown) and n not in ir]
    assert out["bench_tonight"] == expect_bench, (out["bench_tonight"], expect_bench)
    # case 7: moves == minimal diff current -> displayed (UTIL<->UTIL is not a move)
    cur_slot = {snap.pname(s.pid): s.slot for s in me.states if s.pid}
    shown_slot = {r["player"]: r["slot"] for r in lineup}
    need = set()
    for nm, sl in shown_slot.items():
        if nm in ("—", "any player w/o game tonight"):
            continue
        if nm not in cur_slot or cur_slot[nm] != sl:
            need.add(nm)
    told = set()
    for m in moves:
        mm = re.match(r"(?:start|move) (.+?) (?:at|to) (\w+)", m)
        if mm:
            told.add(mm.group(1))
            assert shown_slot.get(mm.group(1)) == mm.group(2), f"move {m!r} disagrees with displayed lineup {shown_slot}"
    assert told == need, f"moves {moves} vs needed changes {sorted(need)}"
    for m in moves:
        mb = re.match(r"bench (.+?)(?::| tonight|$)", m)
        if mb:
            assert mb.group(1) not in shown_slot, f"{m!r} but he is still shown in the lineup"


# ------------------------------------------------------------------------------------------------ case 1
def test_case1_tonight_starter_not_replaced_by_no_game_player_x_none():
    """Claxton (plays tonight, nothing counting yet) in UTIL; planner's chain for that slot is Edey tomorrow."""
    chains = ident_chains()
    chains[8] = [("edey", TOMORROW)]
    snap, me, book, wd = build(CUR, chains)
    out = run(snap, me, book, wd)
    rows = out["lineup"]
    assert rows[8]["player"] == name("clax"), rows[8]
    assert not any("Claxton" in m and m.startswith("bench") for m in out["moves"]), out["moves"]
    assert not any("Edey" in m for m in out["moves"]), out["moves"]
    check_invariants(snap, me, out)


def test_case1_tonight_starter_with_counting_score_not_replaced_by_edey():
    """Same, but Claxton already has an unlocked counting score from earlier in the week (x=22). The planner's
    chain for his slot is Edey tomorrow (it chose to give up the 22 anyway). Keeping Claxton in tonight is a free
    shot: his tonight score either beats the bar (lock it) or Edey's game replaces it tomorrow. Benching him tonight
    for a player with no game tonight can only lose."""
    chains = ident_chains()
    chains[8] = [("edey", TOMORROW)]
    snap, me, book, wd = build(CUR, chains, states_extra={8: dict(x=22.0)})
    out = run(snap, me, book, wd)
    rows = out["lineup"]
    assert rows[8]["player"] == name("clax"), (rows[8], out["moves"])
    assert not any("Claxton" in m and m.startswith("bench") for m in out["moves"]), out["moves"]
    assert not any("Edey" in m for m in out["moves"]), out["moves"]
    check_invariants(snap, me, out)


def test_case1_claxton_after_reseat_with_bam_queen_shuffle():
    """Real-email shape: Bam F, Queen UTIL7, Claxton UTIL8 all play tonight; the planner numbers chains
    F=Queen, UTIL7=Bam, UTIL8=Edey(tomorrow)."""
    chains = ident_chains()
    chains[5], chains[7], chains[8] = [("queen", TONIGHT)], [("bam", TONIGHT)], [("edey", TOMORROW)]
    snap, me, book, wd = build(CUR, chains)
    out = run(snap, me, book, wd)
    names = [r["player"] for r in out["lineup"]]
    assert name("clax") in names and name("edey") not in names, (names, out["moves"])
    assert out["moves"] == [], out["moves"]
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ case 2
def test_case2_bam_queen_slot_shuffle_is_no_move():
    chains = ident_chains()
    chains[5], chains[7] = [("queen", TONIGHT)], [("bam", TONIGHT)]
    snap, me, book, wd = build(CUR, chains)
    out = run(snap, me, book, wd)
    assert out["moves"] == [], out["moves"]
    assert out["lineup"][5]["player"] == name("bam") and out["lineup"][7]["player"] == name("queen")
    check_invariants(snap, me, out)


def test_case2_util_util_swap_is_no_move():
    chains = ident_chains()
    chains[7], chains[8] = [("clax", TONIGHT)], [("queen", TONIGHT)]
    snap, me, book, wd = build(CUR, chains)
    out = run(snap, me, book, wd)
    assert out["moves"] == [], out["moves"]
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ case 3
def test_case3_bench_player_fills_empty_tonight_slot_as_free_shot():
    """SG occupant has no game tonight (plays tomorrow); bench guard Ben plays tonight and is SG-eligible."""
    players = dict(BASE_PLAYERS)
    sched = dict(BASE_SCHED, T2=[TOMORROW], T7=[TONIGHT])
    chains = ident_chains()
    chains[1] = [("sg", TOMORROW)]
    snap, me, book, wd = build(CUR, chains, players=players, sched=sched, mu={"bg": 30.0})
    out = run(snap, me, book, wd)
    row = out["lineup"][1]
    assert row["player"] == name("bg"), row
    assert "free shot" in row["note"]
    shot = [m for m in out["moves"] if "Benchguard" in m]
    assert len(shot) == 1 and "free shot" in shot[0] and "at SG" in shot[0], out["moves"]
    check_invariants(snap, me, out)


def test_case3_free_shot_not_given_to_ineligible_bench_player():
    """Only Edey-like C plays tonight on the bench; SG slot is empty tonight -> he must NOT be placed at SG."""
    sched = dict(BASE_SCHED, T2=[TOMORROW], MEM=[TONIGHT])
    chains = ident_chains()
    chains[1] = [("sg", TOMORROW)]
    snap, me, book, wd = build(CUR, chains, sched=sched)
    out = run(snap, me, book, wd)
    assert out["lineup"][1]["player"] == name("sg"), out["lineup"][1]
    assert out["moves"] == []
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ case 4
def test_case4_no_game_starter_in_unneeded_slot_stays():
    sched = dict(BASE_SCHED, T4=[TOMORROW])
    chains = ident_chains()
    chains[3] = [("sf", TOMORROW)]
    snap, me, book, wd = build(CUR, chains, sched=sched)
    out = run(snap, me, book, wd)
    assert out["lineup"][3]["player"] == name("sf")
    assert out["moves"] == [], out["moves"]
    check_invariants(snap, me, out)


def test_case4_no_game_starter_stays_even_if_chain_names_other_no_game_player():
    """Chain for SF is (another no-game player) tomorrow; current occupant has no game tonight either: stay put."""
    players = dict(BASE_PLAYERS, sf2=("Saul", "Second", "T9", ["SF"]))
    sched = dict(BASE_SCHED, T4=[LATER], T9=[TOMORROW])
    chains = ident_chains()
    chains[3] = [("sf2", TOMORROW), ("sf", LATER)]
    snap, me, book, wd = build(CUR, chains, players=players, sched=sched, bench=("edey", "bg", "sf2"))
    out = run(snap, me, book, wd)
    assert out["lineup"][3]["player"] == name("sf"), out["lineup"][3]
    assert out["moves"] == [], out["moves"]
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ case 5
def test_case5_locked_and_keep_slots_never_change():
    sched = dict(BASE_SCHED, T7=[TONIGHT])
    chains = ident_chains()
    snap, me, book, wd = build(CUR, chains, sched=sched, mu={"bg": 99.0},
                               states_extra={0: dict(x=41.0, locked=True), 2: dict(x=35.0)},
                               frozen={0: 41.0}, keep={2: ("gg", 35.0)})
    out = run(snap, me, book, wd)
    assert out["lineup"][0]["player"] == name("pg") and "LOCKED" in out["lineup"][0]["note"]
    assert out["lineup"][2]["player"] == name("gg")
    assert not any("Point" in m or "Gus Guard" in m for m in out["moves"]), out["moves"]
    check_invariants(snap, me, out)


def test_case5_reseat_never_moves_chain_into_frozen_slot():
    chains = ident_chains()
    chains[7], chains[8] = [("clax", TONIGHT)], [("queen", TONIGHT)]
    snap, me, book, wd = build(CUR, chains, states_extra={6: dict(x=50.0, locked=True)}, frozen={6: 50.0})
    before = me.plan.slots[6].frozen
    out = run(snap, me, book, wd)
    assert me.plan.slots[6].frozen == before and out["lineup"][6]["player"] == name("cc")
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ case 6/7 extra
def test_case6_7_real_planned_start_produces_paired_move():
    """Planner wants bench guard Ben (plays tonight) at SG over Sam, who also plays tonight (x=None)."""
    sched = dict(BASE_SCHED, T7=[TONIGHT])
    chains = ident_chains()
    chains[1] = [("bg", TONIGHT)]
    snap, me, book, wd = build(CUR, chains, sched=sched)
    out = run(snap, me, book, wd)
    assert out["lineup"][1]["player"] == name("bg")
    assert any(m.startswith(f"start {name('bg')} at SG") for m in out["moves"]), out["moves"]
    check_invariants(snap, me, out)


def test_case1_displaced_tonight_starter_fills_empty_slot_not_no_game_bench_player():
    """Email shape #2: planner moves Queen (plays tonight) UTIL->C, displacing Claxton (plays tonight). UTIL's own
    chain is a guard with no game tonight (ineligible at C, so reseat can't undo it). UTIL is empty tonight, so
    Claxton belongs there as a free shot. Bug: Claxton is benched and a no-game player is shown in UTIL."""
    cur = ["pg", "sg", "gg", "sf", "pf", "bam", "clax", "queen", "cc"]
    chains = ident_chains(cur)
    chains[6] = [("queen", TONIGHT)]
    chains[7] = [("bg", TOMORROW)]
    snap, me, book, wd = build(cur, chains)
    out = run(snap, me, book, wd)
    names = [r["player"] for r in out["lineup"]]
    assert name("clax") in names, (names, out["moves"])
    assert not any(m.startswith(f"bench {name('clax')}") for m in out["moves"]), out["moves"]
    check_invariants(snap, me, out)


def test_case1_displaced_tonight_starter_when_departing_occupant_has_score():
    """Same, but the departing occupant (Queen) has a counting score x=26: the free-shot search is skipped
    entirely because it is gated on the *departing* occupant's x."""
    cur = ["pg", "sg", "gg", "sf", "pf", "bam", "clax", "queen", "cc"]
    chains = ident_chains(cur)
    chains[6] = [("queen", TONIGHT)]
    chains[7] = [("bg", TOMORROW)]
    snap, me, book, wd = build(cur, chains, states_extra={7: dict(x=26.0)})
    out = run(snap, me, book, wd)
    names = [r["player"] for r in out["lineup"]]
    assert name("clax") in names and name("bg") not in names, (names, out["moves"])
    check_invariants(snap, me, out)


def test_case7_parked_no_game_player_shown_in_new_slot_has_a_move():
    """A no-game bench player (Ben, guard chain) is displayed in a slot. The moves must say to put him there (or the
    displayed lineup must keep the current occupant)."""
    chains = ident_chains()
    chains[6] = [("queen", TONIGHT)]
    chains[7] = [("bg", TOMORROW)]                # guard chain: can't be re-seated at C, so reseat can't hide it
    cur = ["pg", "sg", "gg", "sf", "pf", "bam", "cc", "queen", "clax"]
    sched = dict(BASE_SCHED, T6=[TOMORROW])       # Cal Center (C) has no game tonight -> Queen moves to C
    snap, me, book, wd = build(cur, chains, sched=sched, states_extra={6: dict(x=30.0)})
    out = run(snap, me, book, wd)
    check_invariants(snap, me, out)


# ------------------------------------------------------------------------------------------------ property sweep
def _random_case(seed):
    import random
    R = random.Random(seed)
    sched = {t: R.choice([[TONIGHT], [TOMORROW], [TONIGHT, LATER], [TOMORROW, LATER]]) for t in BASE_SCHED}
    pool = [p for p in BASE_PLAYERS if p != "ir"]
    chains, taken = [], set()
    for s in SLOTS:
        ch = []
        for d in (TONIGHT, TOMORROW, LATER):
            if R.random() < 0.6:
                c = [p for p in pool if eligible(s, BASE_PLAYERS[p][3]) and d in sched[BASE_PLAYERS[p][2]]
                     and (p, d) not in taken and all(q != p for q, _ in ch)]
                if c:
                    p = R.choice(c)
                    taken.add((p, d))
                    ch.append((p, d))
        chains.append(ch)
    extra = {i: dict(x=float(R.randint(10, 40))) for i in range(9) if R.random() < 0.25}
    return build(list(CUR), chains, sched=sched, states_extra=extra)


def test_property_sweep_cases_1_6_7():
    bad = []
    for seed in range(300):
        snap, me, book, wd = _random_case(seed)
        out = run(snap, me, book, wd)
        po = lambda p: any(g.date == TONIGHT and not g.started for g in snap.week_games(snap.players[p]["team"]))
        shown = {r["player"] for r in out["lineup"]}
        for s in me.states:
            if s.pid and not s.locked and po(s.pid) and snap.pname(s.pid) not in shown:
                # benched a tonight starter: only OK if every slot he fits is used tonight by someone else
                open_fit = [r for r in out["lineup"] if not r.get("game") and eligible(r["slot"], snap.players[s.pid]["fantasy_positions"])]
                if open_fit:
                    bad.append((seed, "case1", snap.pname(s.pid), [r["slot"] for r in open_fit]))
        try:
            check_invariants(snap, me, out)
        except AssertionError as e:
            bad.append((seed, "case6/7", str(e)[:160]))
    assert not bad, f"{len(bad)} violations, first: {bad[:3]}"


# ------------------------------------------------------------------------------------------------ held starters
def held_setup(choice):
    """SG holds a counting 35.0 and plays again tomorrow; bench guard Ben plays tonight and fits the slot."""
    sched = dict(BASE_SCHED, T2=[TOMORROW], T7=[TONIGHT])
    chains = ident_chains()
    chains[1] = [("sg", TOMORROW)]
    snap, me, book, wd = build(CUR, chains, players=dict(BASE_PLAYERS), sched=sched, mu={"bg": 30.0},
                               states_extra={1: dict(x=35.0, open_decision=True)})
    me.decisions = [SimpleNamespace(slot_index=1, pid="sg", x=35.0, choice=choice)]
    return snap, me, run(snap, me, book, wd)


def test_starter_the_plan_holds_is_not_benched_for_a_free_shot():
    snap, me, out = held_setup("hold")
    assert out["lineup"][1]["player"] == name("sg") and "holding 35.0" in out["lineup"][1]["note"]
    assert out["moves"] == [], out["moves"]
    check_invariants(snap, me, out)


def test_starter_the_plan_benches_still_gives_way():
    snap, me, out = held_setup("ride")
    assert out["lineup"][1]["player"] == name("bg")
    check_invariants(snap, me, out)
