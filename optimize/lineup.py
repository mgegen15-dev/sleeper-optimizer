"""Joint lineup + lock planner for the rest of a week.

Each starting slot ends the week with ONE game: a locked one, or the final game its occupant played
while in the slot. A slot can be "streamed": player A on Friday (lock if great), else bench A and
start B on Sunday. So each slot faces a chronological *sequence* of games, possibly from different
players, and its value is the optimal-stopping value of that sequence (see lock.py).

We build the sequences by backward induction over days. Going from the last day to today, for each
day we solve an assignment problem (Hungarian algorithm): which of that day's playing players goes
into which open slot, maximising the total increase in slot values
    gain(p, s) = f_s(E[max(X_p, C_s)]) - f_s(C_s)
where C_s is slot s's continuation value from later days (None if nothing later, then E[X_p]), and
f_s(v) = max(x_s, v) accounts for a value x_s the slot could keep right now. Position eligibility
and "one slot per player per day" are enforced by the assignment. Locked slots are frozen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from data.news import game_model
from model.distributions import ModelBook, expected_max
from optimize.lock import eligible

NEG = -1e9


@dataclass
class Step:
    pid: str
    game: object
    threshold: float | None    # lock this game if score >= threshold (None = last game, forced)


@dataclass
class SlotPlan:
    index: int
    slot: str
    frozen: float | None = None
    option: float | None = None       # value the slot can keep now (current occupant's counting game)
    option_pid: str | None = None
    keep: bool = False                # True: keep the option, ignore the sequence
    seq: list = field(default_factory=list)
    fallback: object = None           # (pid, game): who fills the slot if the last player is ruled OUT before tip
    hold: object = None               # (pid, x): held counting score, locked instead if he's ruled out before tip
    value: float = 0.0


@dataclass
class Plan:
    slots: list
    ev: float
    day_assign: dict                  # date -> {slot_index: pid}


def _tipkey(g):
    tip = getattr(g, "tip", None)
    return (g.date, tip.isoformat() if tip is not None else "")


def chain_value(book, steps) -> float | None:
    """Optimal-stopping value of a slot facing `steps` in order, ignoring couplings with other slots."""
    V = None
    for st in reversed(steps):
        m, fac = game_model(book, st.pid, st.game)
        V = m.expected(fac) if V is None else float(expected_max(m, V, fac)[0])
    return V


def G_ok(gain):
    return gain > -1e-9


def plan_week(book: ModelBook, slot_names: list, pool: list, games_by_pid: dict, positions: dict,
              frozen: dict | None = None, options: dict | None = None, pinned: dict | None = None,
              blocked: dict | None = None, holds: dict | None = None, current: dict | None = None) -> Plan:
    """pool: pids available to start. games_by_pid: pid -> remaining Games (chronological).
    frozen: slot -> locked value. options: slot -> (pid, x). pinned: (pid, date) -> slot (game in progress, or
    a held player's next game). holds: slot -> (pid, x): a lockable counting score held through his next game;
    if he's ruled out before that tip, x is locked instead. current: pid -> slot he sits in now (tie-break only).

    A player may stream through DIFFERENT slots on different days (slot 1 tonight, slot 2 on Thursday). If he
    plays tonight in slot s while his later games sit in other slots, locking him tonight costs those slots
    delta_p = sum_t (C_t - C_t without him), so his lock bar tonight is C_s + delta_p. A game that adds nothing
    in expectation but costs nothing (a free shot into a slot nobody else uses that day) is still scheduled:
    it is a free option and the plan's EV and the simulation must see it."""
    frozen, options, pinned, blocked = frozen or {}, options or {}, pinned or {}, blocked or {}
    holds, current = holds or {}, current or {}
    # blocked: slot -> date. The slot's occupant is being held (his counting score stays alive until his
    # next game), so no one else can play in that slot before that date without forfeiting it.
    S = len(slot_names)
    C = [None] * S
    seqs = [[] for _ in range(S)]
    opt = [options[s][1] if s in options else None for s in range(S)]
    later_in = {}                     # pid -> set of slots where he has later steps

    def f(s, v):
        base = opt[s] if opt[s] is not None else 0.0
        return base if v is None else max(base, v)

    def delta(pid, s):
        d_ = 0.0
        for t in later_in.get(pid, ()):
            if t == s or C[t] is None:
                continue
            rest = chain_value(book, [st for st in seqs[t] if st.pid != pid])
            d_ += max(0.0, f(t, C[t]) - f(t, rest))
        return d_

    days = sorted({g.date for pid in pool for g in games_by_pid.get(pid, [])}, reverse=True)
    day_assign = {}
    EPS_FREE = 1e-6
    # Tonight (the first day) only: keeping a player in the seat he's in is worth up to STAY points. Later days are
    # re-planned on every run anyway, so a cross-slot shuffle tonight that the chains rate a few tenths higher is
    # mostly an artifact of how the chains were built, and it costs Michael pointless moves.
    STAY = 0.3
    first = days[-1] if days else None
    for d in days:
        P = [(pid, g) for pid in pool for g in games_by_pid.get(pid, []) if g.date == d]
        if not P:
            continue
        G = np.full((len(P), S), NEG)
        newv = np.zeros((len(P), S))
        thr = np.full((len(P), S), np.nan)
        for i, (pid, g) in enumerate(P):
            m, fac = game_model(book, pid, g)
            pin = pinned.get((pid, d))
            if pin is None and m.expected(fac) <= 1e-9:
                continue                                    # ruled out: no point seating him for that game
            for s in range(S):
                if s in frozen or not eligible(slot_names[s], positions.get(pid)):
                    continue
                if pin is not None and pin != s:
                    continue
                if pin is None and s in blocked and d < blocked[s]:
                    continue
                if pin is None and s in blocked and d == blocked[s] and holds.get(s, (None,))[0] != pid:
                    continue
                dl = delta(pid, s)
                bar = (C[s] or 0.0) + dl
                if C[s] is None and dl <= 1e-12:
                    nv, th = m.expected(fac), np.nan            # last game in this slot: forced
                else:
                    nv, th = float(expected_max(m, bar, fac)[0]) - dl, bar
                h = holds.get(s)
                if h is not None and h[0] == pid and pin == s:
                    # ruled out before tip -> lock his x instead (nothing forfeited)
                    nv += (1 - m.p_play) * (max(h[1], bar) - max(0.0, bar))
                newv[i, s], thr[i, s] = nv, th
                gain = f(s, nv) - f(s, C[s])
                if opt[s] is None and gain > -1e-9:
                    # free shot: costs nothing. Tonight, seating one more player who plays outranks keeping seats.
                    gain = max(gain, 0.0) + (2 * STAY if d == first else 0.0) + EPS_FREE * (1 + m.expected(fac) / 100)
                if d == first and current.get(pid) == s and G_ok(gain):
                    gain += STAY
                G[i, s] = gain + (1e6 if pin == s else 0.0)
        rows, cols = linear_sum_assignment(G, maximize=True)
        day_assign[d] = {}
        for i, s in zip(rows, cols):
            if G[i, s] <= 1e-9:
                continue
            pid, g = P[i]
            th = thr[i, s]
            seqs[s].insert(0, Step(pid, g, None if np.isnan(th) else float(th)))
            C[s] = newv[i, s]
            day_assign[d][int(s)] = pid
            later_in.setdefault(pid, set()).add(int(s))
    out, ev = [], 0.0
    for s in range(S):
        sp = SlotPlan(s, slot_names[s])
        if s in frozen:
            sp.frozen = sp.value = frozen[s]
        else:
            if s in options:
                sp.option_pid, sp.option = options[s]
            sp.seq = seqs[s]
            sp.hold = holds.get(s)
            seq_v = C[s]
            sp.keep = sp.option is not None and (seq_v is None or sp.option >= seq_v)
            sp.value = f(s, seq_v)
            if sp.keep:
                sp.seq = []
                for da in day_assign.values():
                    da.pop(s, None)
        ev += sp.value
        out.append(sp)
    # "wait for news": if the last player in a slot is questionable, his status is known before tip; if he is
    # ruled out (DNP = 0, nothing forfeited) the slot can take an unused player whose game is later.
    # Each (player, game) backs up at most one slot.
    used_on = {}
    for d, a in day_assign.items():
        for s_, p_ in a.items():
            used_on.setdefault(p_, set()).add(d)
    claimed = set()
    for sp in out:
        if not sp.seq or sp.frozen is not None or sp.keep:
            continue
        last = sp.seq[-1]
        m_last, _ = game_model(book, last.pid, last.game)
        if m_last.p_play >= 0.95:
            continue
        best, best_v = None, 0.0
        for pid in pool:
            if pid == last.pid or not eligible(slot_names[sp.index], positions.get(pid)):
                continue
            for g in games_by_pid.get(pid, []):
                later = g.date > last.game.date or (g.date == last.game.date and g.tip and last.game.tip and g.tip >= last.game.tip)
                if not later or g.date in used_on.get(pid, ()) or (pid, g.date) in claimed:
                    continue
                mm, ff = game_model(book, pid, g)
                v = mm.expected(ff)
                if v > best_v:
                    best, best_v = (pid, g), v
        sp.fallback = best
        if best:
            claimed.add((best[0], best[1].date))
    return Plan(out, ev, day_assign)
