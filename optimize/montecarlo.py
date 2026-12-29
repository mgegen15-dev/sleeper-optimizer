"""Monte Carlo of the rest of the week and the lock/ride decision engine.

Draws use common random numbers: the outcome of (player, game) is generated from a seed derived
from (seed, player, date), so "lock" and "ride" scenarios are compared on identical game outcomes.
That removes most simulation noise from the *difference* in P(win), like pricing two options on
the same Monte Carlo paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data.news import game_model
from model.distributions import ModelBook, stable_seed
from optimize.lineup import Plan, plan_week
from optimize.lock import infer_slots


class Draws:
    def __init__(self, book: ModelBook, n: int, seed: int, live: dict | None = None):
        self.book, self.n, self.seed = book, n, seed
        self.live = live
        self._c = {}

    def _draw(self, pid: str, game):
        key = (pid, game.date)
        if key not in self._c:
            m, fac = game_model(self.book, pid, game)
            rng = np.random.default_rng(stable_seed(self.seed, pid, game.date))
            playing = rng.random(self.n) < m.p_play
            idx = rng.integers(0, len(m.R), self.n)
            full = m.mu * fac * m.R[idx]
            live = (self.live or {}).get(pid)
            rem = getattr(game, "remaining", None)
            if getattr(game, "started", False) and not getattr(game, "final", False) and live is not None and rem is not None:
                # game in progress: what he has + a pro-rated share of a normal game for the time left. Points on
                # the board prove he's playing; with none yet, he may still be inactive (DNP draw applies).
                playing = playing | (live != 0)
                self._c[key] = (np.where(playing, live + rem * full, live), playing)
            else:
                self._c[key] = (np.where(playing, full, 0.0), playing)
        return self._c[key]

    def get(self, pid: str, game) -> np.ndarray:
        return self._draw(pid, game)[0]

    def played(self, pid: str, game) -> np.ndarray:
        """True where he plays (False = ruled out / DNP, known before tip)."""
        return self._draw(pid, game)[1]


def simulate_plan(plan: Plan, draws: Draws) -> np.ndarray:
    tot, val = _simulate(plan, draws)
    for s in val:
        tot = tot + val[s]
    # a stream whose lock frees the slot's later games: on paths where the early player was locked, the week is
    # played by the plan with those games moved into other slots (same draws, so tonight is identical)
    for w in getattr(plan, "swaps", None) or []:
        if not (w.applied and w.freed):
            continue
        alt = _freed_plan(plan, w)
        lock = _first_take(alt, draws, w.slot_index)
        if lock is not None and lock.any():
            tot = np.where(lock, simulate_plan(alt, draws), tot)
    return tot


def _freed_plan(plan, w):
    import copy
    d, mods = w.freed["date"], w.freed["mods"]
    slots = []
    for sp in plan.slots:
        sp2 = copy.copy(sp)
        if sp.index == w.slot_index:
            sp2.seq = [st for st in sp.seq if st.game.date <= d]
            sp2.fallback = None
        elif sp.index in mods:
            sp2.seq = [st for st in sp.seq if st.game.date <= d] + list(mods[sp.index])
        slots.append(sp2)
    sw = [copy.copy(x) for x in plan.swaps]
    for x in sw:
        if x.slot_index == w.slot_index and x.date == w.date:
            x.freed = None
    return Plan(slots, plan.ev, plan.day_assign, sw)


def _first_take(plan, draws, s):
    """Paths on which slot s's first step (the early player) was taken, i.e. locked."""
    sp = plan.slots[s]
    if not sp.seq or sp.seq[0].threshold is None:
        return None
    st = sp.seq[0]
    x = draws.get(st.pid, st.game)
    return x >= st.threshold


def _simulate(plan: Plan, draws: Draws, gone0: dict | None = None):
    """(constant part, per-slot values). Final team total per simulation, following the plan's threshold (lock) policy.
    All slots are walked together in tip order, because one player can appear in several slots on different
    days: once he's locked (or ends the week) in one slot, his later steps elsewhere are skipped on that path.
    A slot's fallback player (used when the last player is ruled out before tip) backs up one slot per path."""
    n = draws.n
    tot = np.zeros(n)
    events = []
    for sp in plan.slots:
        if sp.frozen is not None:
            tot += sp.frozen
        elif sp.keep:
            tot += sp.option
        elif sp.seq:
            for k, st in enumerate(sp.seq):
                tip = getattr(st.game, "tip", None)
                events.append(((st.game.date, tip.isoformat() if tip is not None else ""), sp.index, k, sp, st))
        elif sp.option is not None:
            tot += sp.option
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    val, done = {}, {}
    gone, fb_used = dict(gone0 or {}), {}
    first_take, first_avail = {}, {}
    no = np.zeros(n, bool)
    for _, s, k, sp, st in events:
        if s not in val:
            val[s], done[s] = np.zeros(n), np.zeros(n, bool)
        avail = ~done[s] & ~gone.get(st.pid, no)
        x = draws.get(st.pid, st.game)
        pl = draws.played(st.pid, st.game)
        if k == 0 and sp.hold is not None and sp.hold[0] == st.pid:
            out = avail & ~pl                                   # ruled out before tip: lock the held score
            val[s][out] = sp.hold[1]
            done[s] |= out
            gone[st.pid] = gone.get(st.pid, no) | out
            avail &= ~out
        last = k == len(sp.seq) - 1
        if last and sp.fallback is not None:
            fpid, fg = sp.fallback
            key = (fpid, fg.date)
            use = avail & ~pl & ~fb_used.get(key, no) & ~gone.get(fpid, no)
            x = np.where(use, draws.get(fpid, fg), x)        # swap in the fallback, no forfeit
            fb_used[key] = fb_used.get(key, no) | use
            gone[fpid] = gone.get(fpid, no) | use
        take = avail if st.threshold is None else (avail & (x >= st.threshold))
        if k == 0:
            first_take[s], first_avail[s] = take, avail
        val[s][take] = x[take]
        done[s] |= take
        gone[st.pid] = gone.get(st.pid, no) | (take & ~(last & (sp.fallback is not None) & ~pl))
    # same-night streams with a spill: on paths where the early player was locked, the late player takes another
    # slot t whose early player T scored under W (T's score is dropped, the late player then t's later chain)
    for w in getattr(plan, "swaps", None) or []:
        sp_ = w.spill if w.applied else None
        if not sp_ or w.slot_index not in first_take or sp_["t"] not in first_avail:
            continue
        t = sp_["t"]
        x_t = draws.get(sp_["T"], sp_["T_game"])
        mask = first_take[w.slot_index] & first_avail[t] & (x_t < sp_["W"])
        if not mask.any():
            continue
        v = None
        for st in reversed(sp_["later"]):
            x = draws.get(st.pid, st.game)
            v = x if (v is None or st.threshold is None) else np.where(x >= st.threshold, x, v)
        x_l = draws.get(w.late, w.late_game)
        v = x_l if v is None else np.where(x_l >= sp_["thr_L"], x_l, v)
        val[t] = np.where(mask, v, val[t])
    return tot, val


def p_win(me: np.ndarray, opp: np.ndarray) -> float:
    return float(np.mean(me > opp) + 0.5 * np.mean(me == opp))


@dataclass
class Decision:
    slot_index: int
    slot: str
    pid: str
    x: float
    choice: str = "ride"
    ev_lock: float = 0.0
    ev_ride: float = 0.0
    threshold: float = 0.0            # x at which lock and ride have equal expected points
    pwin_lock: float | None = None
    pwin_ride: float | None = None
    next_game: object = None
    lockable: bool = True
    pwin_hold: float | None = None      # keep him in the slot until his next game (no lock)
    pwin_bench: float | None = None     # bench him now and use the slot: forfeits his counting score


@dataclass
class TeamWeek:
    rid: int
    states: list
    plan: Plan
    totals: np.ndarray
    decisions: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)

    @property
    def ev(self):
        return float(self.totals.mean())


def team_inputs(snap, rid: int, roster_override=None, available_from: dict | None = None, reported: dict | None = None,
                extra_reserve=()) -> dict:
    if reported is None:
        reported = (getattr(snap, "reported_locks", None) or {}).get(rid)
    states = infer_slots(snap, rid, reported=reported)
    r = snap.roster(rid)
    reserve = set(r.get("reserve") or []) | {str(p) for p in extra_reserve}
    roster = [str(p) for p in (roster_override if roster_override is not None else r["players"])]
    frozen = {s.index: s.x for s in states if s.locked}
    frozen_p = {s.pid for s in states if s.locked}
    occupant = {s.pid: s.index for s in states if s.pid}
    pool = [p for p in roster if p not in reserve and p not in frozen_p]
    games, pinned = {}, {}
    for pid in pool:
        team = snap.players.get(pid, {}).get("team")
        gl = []
        for g in snap.week_games(team) if team else []:
            if g.final:
                continue
            if g.started:                    # in progress: only counts for the slot he's sitting in
                if pid in occupant:
                    pinned[(pid, g.date)] = occupant[pid]
                    gl.append(g)
                continue
            if available_from and pid in available_from and g.date < available_from[pid]:
                continue
            gl.append(g)
        games[pid] = gl
    options = {s.index: (s.pid, s.x) for s in states if s.x is not None and not s.locked and s.done and s.pid in roster}
    positions = {p: snap.players.get(p, {}).get("fantasy_positions") for p in roster}
    slot_names = [s for s in snap.league["roster_positions"] if s != "BN"]
    return dict(states=states, frozen=frozen, pool=pool, games=games, pinned=pinned, options=options,
                positions=positions, slot_names=slot_names, roster=roster)


def build_plan(book, inp, choices: dict) -> Plan:
    """choices per open decision: "lock" (freeze his score), "hold" (keep him in the slot until his next
    game; his score is dropped once that game starts), "ride" (bench him now: forfeits the score, frees the slot)."""
    frozen = dict(inp["frozen"])
    pool = list(inp["pool"])
    options = dict(inp["options"])
    blocked, holds = {}, {}
    pinned = dict(inp["pinned"])
    for s in inp["states"]:
        if s.open_decision and s.pid in inp["roster"]:
            c = choices.get(s.index)
            if c == "lock" and s.lockable:
                frozen[s.index] = s.x
                pool = [p for p in pool if p != s.pid]
            elif c == "hold" and s.next_game is not None:
                blocked[s.index] = s.next_game.date
                if s.pid in inp["games"] and any(g.date == s.next_game.date for g in inp["games"][s.pid]):
                    pinned.setdefault((s.pid, s.next_game.date), s.index)   # riding = he plays his next game in this slot
                    if s.lockable and s.x is not None:
                        holds[s.index] = (s.pid, s.x)       # ruled out before that tip -> lock x then
    for s in inp["states"]:
        # stats pending: his real counting score is the unposted game. Keep him seated until it posts.
        if s.pending and not s.locked and s.next_game is not None and s.pid in pool and s.index not in frozen:
            blocked.setdefault(s.index, s.next_game.date)
            if any(g.date == s.next_game.date for g in inp["games"].get(s.pid, [])):
                pinned.setdefault((s.pid, s.next_game.date), s.index)
    current = {s.pid: s.index for s in inp["states"] if s.pid}
    return plan_week(book, inp["slot_names"], pool, inp["games"], inp["positions"], frozen, options, pinned, blocked,
                     holds, current)


def solve_team(snap, rid, book, draws, vs: np.ndarray | None = None, inp=None, passes: int = 2) -> TeamWeek:
    """Pick lock/ride for every open decision. Without `vs`: maximise expected points (used for the
    opponent: best lineup + threshold policy). With `vs` (opponent totals): maximise P(win)."""
    inp = inp or team_inputs(snap, rid)
    opens = [s for s in inp["states"] if s.open_decision and s.pid in inp["roster"]]
    choices = {s.index: "hold" for s in opens}
    cache = {}

    def evaluate(ch):
        key = tuple(sorted(ch.items()))
        if key not in cache:
            pl = build_plan(book, inp, ch)
            tot = simulate_plan(pl, draws)
            cache[key] = (pl, tot, pl.ev if vs is None else p_win(tot, vs))
        return cache[key]

    for _ in range(passes):          # coordinate ascent: flip one decision at a time if it helps
        changed = False
        for s in opens:
            for c in (["lock"] if s.lockable else []) + ["hold", "ride"]:
                if c == choices[s.index]:
                    continue
                alt = {**choices, s.index: c}
                if evaluate(alt)[2] > evaluate(choices)[2] + 1e-12:
                    choices, changed = alt, True
        if not changed:
            break
    plan, tot, _ = evaluate(choices)
    decs = []
    for s in opens:
        hd = evaluate({**choices, s.index: "hold"})
        bn = evaluate({**choices, s.index: "ride"})
        lk = evaluate({**choices, s.index: "lock"}) if s.lockable else None
        best_ride = hd if hd[0].ev >= bn[0].ev else bn
        d = Decision(s.index, s.slot, s.pid, s.x, choices[s.index], lk[0].ev if lk else float("nan"), best_ride[0].ev,
                     (s.x + (best_ride[0].ev - lk[0].ev)) if lk else float("nan"), next_game=s.next_game, lockable=s.lockable)
        if vs is not None:
            d.pwin_lock = p_win(lk[1], vs) if lk else None
            d.pwin_hold, d.pwin_bench = p_win(hd[1], vs), p_win(bn[1], vs)
            d.pwin_ride = max(d.pwin_hold, d.pwin_bench)
        decs.append(d)
    return TeamWeek(rid, inp["states"], plan, tot, decs, inp)
