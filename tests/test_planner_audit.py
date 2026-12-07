"""Planner/simulation audit (2026-12-07): per-day slots, free shots, cross-slot lock bars, hold-then-lock,
fallback used once, in-progress DNP. Synthetic players only (repo is public)."""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from model.distributions import PlayerModel
from optimize.lock import SlotState
from optimize.lineup import plan_week
from optimize.montecarlo import Draws, simulate_plan, solve_team

TZ = ZoneInfo("America/Chicago")
DAY = {k: f"2026-12-{7 + i:02d}" for i, k in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}


class G:
    def __init__(self, date, hh=19, started=False, final=False, remaining=None):
        self.date, self.opp, self.game_id = date, None, f"g{date}{hh}"
        self.tip = datetime.fromisoformat(f"{date}T{hh:02d}:00").replace(tzinfo=TZ)
        self.started, self.final, self.remaining = started, final, remaining


class Book:
    def __init__(self, models):
        self.m = models

    def get(self, pid):
        return self.m[pid]

    def opp_factor(self, pid, opp):
        return 1.0


R = np.random.default_rng(0).gamma(9, 1 / 9, 4000)
R = R / R.mean()


def M(pid, mu, p=0.97, r=None):
    return PlayerModel(pid, float(mu), R if r is None else np.array(r, float), p, "F", 20)


# Shaped like the Dec 7 lineup that went wrong: a 22-pt center (CTR1) starting at UTIL plays tonight, the C slot's
# occupant (BIG) plays Thursday, a bench center (CTR2) plays Tuesday. Nobody else uses CTR1's UTIL slot tonight.
WEEK = {
    "PG1": (30, .97, ["PG"], ["Tue", "Thu", "Sat"]),
    "SG1": (20, .97, ["SG", "SF"], ["Mon", "Wed", "Fri", "Sun"]),
    "G1": (45, .97, ["PG", "SG"], ["Thu", "Sat"]),
    "SF1": (28, .97, ["SF", "PF"], ["Thu", "Sat"]),
    "PF1": (60, .60, ["PF"], ["Mon", "Wed", "Fri", "Sun"]),
    "F1": (40, .97, ["PF", "C"], ["Mon", "Wed", "Sat"]),
    "BIG": (50, .90, ["PF", "C"], ["Thu", "Sat"]),
    "CTR1": (22, .97, ["C"], ["Mon", "Wed", "Fri", "Sun"]),
    "U2": (30, .97, ["PF", "C"], ["Mon", "Wed", "Fri"]),
    "B1": (42, .90, ["PG", "SG"], ["Thu", "Sat"]),
    "B2": (24, .97, ["PG", "SG"], ["Tue", "Thu", "Sat"]),
    "B3": (24, .97, ["SF", "PF"], ["Thu", "Sat"]),
    "B4": (22, .97, ["PG"], ["Thu", "Sat"]),
    "B5": (20, .97, ["SF", "PF"], ["Thu", "Sun"]),
    "CTR2": (30, .97, ["C"], ["Tue", "Thu", "Sat"]),
}
SLOTS = ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]
NOW = ["PG1", "SG1", "G1", "SF1", "PF1", "F1", "BIG", "CTR1", "U2"]


def week():
    book = Book({p: M(p, mu, pp) for p, (mu, pp, _, _) in WEEK.items()})
    games = {p: [G(DAY[d]) for d in v[3]] for p, v in WEEK.items()}
    pos = {p: v[2] for p, v in WEEK.items()}
    return book, games, pos


def test_center_playing_tonight_is_started_not_parked():
    book, games, pos = week()
    cur = {p: i for i, p in enumerate(NOW)}
    plan = plan_week(book, SLOTS, list(WEEK), games, pos, current=cur)
    tonight = plan.day_assign[DAY["Mon"]]
    assert "CTR1" in tonight.values(), "a starter who plays tonight with an open slot is a free shot"
    slot = next(k for k, v in tonight.items() if v == "CTR1")
    assert SLOTS[slot] == "UTIL", "he stays at UTIL (UTIL<->UTIL isn't a move)"
    # every slot nobody else uses tonight that a tonight player could fill is filled
    playing = {p for p, gl in games.items() if any(g.date == DAY["Mon"] for g in gl)}
    assert playing <= set(tonight.values())


def test_free_shot_raises_plan_value_and_sim_agrees():
    book, games, pos = week()
    plan = plan_week(book, SLOTS, list(WEEK), games, pos)
    no_mon = {p: [g for g in gl if g.date != DAY["Mon"]] for p, gl in games.items()}
    base = plan_week(book, SLOTS, list(WEEK), no_mon, pos)
    assert plan.ev >= base.ev - 1e-9
    tot = simulate_plan(plan, Draws(book, 60000, 3))
    assert tot.mean() == pytest.approx(plan.ev, rel=0.01)


def test_player_can_use_different_slots_on_different_days():
    # Slots C and UTIL. X (C) plays Mon+Thu; Y (C) plays Thu only; Z (any) plays Mon only.
    # Best: Mon C=X? No: Mon X and Z both play (two slots free), Thu X and Y both play. X can sit in either slot.
    book = Book({"X": M("X", 30), "Y": M("Y", 30), "Z": M("Z", 30)})
    games = {"X": [G(DAY["Mon"]), G(DAY["Thu"])], "Y": [G(DAY["Thu"])], "Z": [G(DAY["Mon"])]}
    pos = {"X": ["C"], "Y": ["C"], "Z": ["PF"]}
    plan = plan_week(book, ["C", "UTIL"], list(games), games, pos)
    assert set(plan.day_assign[DAY["Mon"]].values()) == {"X", "Z"}
    assert set(plan.day_assign[DAY["Thu"]].values()) == {"X", "Y"}


def test_cross_slot_lock_bar_includes_what_his_later_slot_loses():
    # X plays Mon in a slot whose later value is 0, and Thu in another slot where he's the only option.
    # Locking X on Monday costs the Thursday slot his game, so the Monday bar must be > 0.
    book = Book({"X": M("X", 30), "Y": M("Y", 30)})
    games = {"X": [G(DAY["Mon"]), G(DAY["Thu"])], "Y": [G(DAY["Thu"])]}
    pos = {"X": ["C"], "Y": ["PG"]}
    plan = plan_week(book, ["UTIL", "C"], list(games), games, pos)
    mon = [st for sp in plan.slots for st in sp.seq if st.game.date == DAY["Mon"]]
    assert mon and mon[0].pid == "X" and mon[0].threshold is not None and mon[0].threshold > 20
    tot = simulate_plan(plan, Draws(book, 60000, 5))
    assert tot.mean() == pytest.approx(plan.ev, rel=0.02)


def test_simulation_never_uses_a_locked_player_twice():
    book = Book({"X": M("X", 30), "Y": M("Y", 30)})
    games = {"X": [G(DAY["Mon"]), G(DAY["Thu"])], "Y": [G(DAY["Thu"])]}
    pos = {"X": ["C"], "Y": ["PG"]}
    plan = plan_week(book, ["UTIL", "C"], list(games), games, pos)
    d = Draws(book, 40000, 9)
    tot = simulate_plan(plan, d)
    feasible = np.maximum(d.get("X", games["X"][0]), d.get("X", games["X"][1])) + d.get("Y", games["Y"][0])
    assert np.all(tot <= feasible + 1e-9)


def test_fallback_backs_up_one_slot_only():
    sun1, sun6 = G(DAY["Sun"], 12), G(DAY["Sun"], 17)
    book = Book({"A1": M("A1", 60, 0.6, (0.9, 1, 1.1)), "A2": M("A2", 60, 0.6, (0.9, 1, 1.1)),
                 "B": M("B", 20, 0.97, (0.9, 1, 1.1))})
    games = {"A1": [sun1], "A2": [sun1], "B": [sun6]}
    pos = {p: ["SF"] for p in games}
    plan = plan_week(book, ["UTIL", "UTIL"], list(games), games, pos)
    assert sum(1 for sp in plan.slots if sp.fallback) == 1
    d = Draws(book, 50000, 3)
    tot = simulate_plan(plan, d)
    both_out = ~d.played("A1", sun1) & ~d.played("A2", sun1)
    assert np.allclose(tot[both_out], d.get("B", sun6)[both_out])


def test_hold_locks_x_if_ruled_out_before_tip():
    # A has 30 counting (lockable), one game left Friday, 60% to play, scores >= 40.5 when he plays.
    # Wait for the injury report: lock 30 if he's out, else ride. EV 0.6*45 + 0.4*30 = 39 > 30 (lock now).
    fri = G(DAY["Fri"])
    book = Book({"A": M("A", 45, 0.6, (0.9, 1.0, 1.1))})
    st = SlotState(0, "UTIL", "A", x=30.0, open_decision=True, next_game=fri, lockable=True)
    inp = dict(states=[st], frozen={}, pool=["A"], games={"A": [fri]}, pinned={}, options={},
               positions={"A": ["SF"]}, slot_names=["UTIL"], roster=["A"])
    tw = solve_team(None, 0, book, Draws(book, 20000, 1), inp=inp)
    assert tw.decisions[0].choice == "hold"
    assert tw.decisions[0].ev_ride == pytest.approx(39, abs=0.5)


def test_in_progress_inactive_player_gets_nothing():
    g = G(DAY["Tue"], started=True, remaining=0.9)
    d = Draws(Book({"X": M("X", 40, 0.0)}), 10000, 5, live={"X": 0.0})
    assert d.get("X", g).mean() < 1.0
    d2 = Draws(Book({"X": M("X", 40, 0.0)}), 10000, 5, live={"X": 12.0})   # points on the board: he's playing
    assert d2.get("X", g).min() >= 12.0


def test_tonight_players_keep_their_seats():
    # Nobody new plays tonight beyond the current starters, so tonight needs zero moves.
    book, games, pos = week()
    cur = {p: i for i, p in enumerate(NOW)}
    plan = plan_week(book, SLOTS, list(WEEK), games, pos, current=cur)
    tonight = plan.day_assign[DAY["Mon"]]
    for s, p in tonight.items():
        assert p in cur and SLOTS[cur[p]] == SLOTS[s], f"{p} moved {SLOTS[cur[p]]} -> {SLOTS[s]}"


def test_ruled_out_player_is_not_seated_tonight():
    book, games, pos = week()
    book.m["PF1"] = M("PF1", 60, 0.0)                 # OUT for all games -> never seated
    plan = plan_week(book, SLOTS, list(WEEK), games, pos)
    assert all("PF1" not in a.values() for a in plan.day_assign.values())


def test_free_shot_beats_keeping_a_seat():
    # X sits in G and plays tonight; bench guard Y plays tonight and can only use G or UTIL... UTIL is taken by Z
    # (plays tonight). X is also SF-eligible and SF is empty tonight: X should slide to SF so Y gets a game.
    book = Book({"X": M("X", 30), "Y": M("Y", 25), "Z": M("Z", 30)})
    mon = DAY["Mon"]
    games = {"X": [G(mon)], "Y": [G(mon)], "Z": [G(mon)]}
    pos = {"X": ["SG", "SF"], "Y": ["PG"], "Z": ["C"]}
    plan = plan_week(book, ["G", "SF", "UTIL"], list(games), games, pos, current={"X": 0, "Z": 2})
    assert set(plan.day_assign[mon].values()) == {"X", "Y", "Z"}


def test_out_tonight_starter_does_not_trigger_seat_shuffle():
    # PF1 sits out tonight (no game counted), U2 plays tonight at UTIL. Tonight's players are all current starters,
    # so whatever the chains prefer, tonight must need zero moves (who first, then fewest moves).
    book, games, pos = week()
    games["PF1"] = [g for g in games["PF1"] if g.date != DAY["Mon"]]
    cur = {p: i for i, p in enumerate(NOW)}
    for seed in range(5):                              # vary projections a bit to shake chain preferences
        rng = np.random.default_rng(seed)
        for p in book.m:
            book.m[p] = M(p, WEEK[p][0] * rng.uniform(0.8, 1.2), WEEK[p][1])
        plan = plan_week(book, SLOTS, list(WEEK), games, pos, current=cur)
        for s, p in plan.day_assign[DAY["Mon"]].items():
            assert SLOTS[cur[p]] == SLOTS[s], f"seed {seed}: {p} moved {SLOTS[cur[p]]} -> {SLOTS[s]}"
