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
class Swap:
    """Same-night stream in one slot: `early` starts; after his game, lock him if he scored >= bar, otherwise bench
    him and start `late` before his tip (Dec 29 2026: Grayson Allen early, Tyrese Maxey at 9 PM)."""
    slot_index: int
    date: str
    early: str
    early_game: object
    late: str
    late_game: object
    bar: float
    gain: float                       # week points over the slot without the extra game
    applied: bool = False
    spill: object = None            # if the early player is locked, the late one moves here instead (see _spill)
    freed: object = None            # dict(F, mods, date): if he is locked, freed games go to other slots (see freed)
    steps: list = field(default_factory=list)       # the slot's steps with the stream
    old_steps: list = field(default_factory=list)   # ... and without it


@dataclass
class Plan:
    slots: list
    ev: float
    day_assign: dict                  # date -> {slot_index: pid}
    swaps: list = field(default_factory=list)   # same-night streams: applied ones are in the slots, others priced only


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


def plan_week(book: ModelBook, slot_names: list, pool: list, games_by_pid: dict, positions: dict,
              frozen: dict | None = None, options: dict | None = None, pinned: dict | None = None,
              blocked: dict | None = None, holds: dict | None = None, current: dict | None = None,
              _reseated: bool = False, _streams: bool = True) -> Plan:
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
    # Tonight, seating one more player who plays is preferred over small chain-value differences (it's a free option;
    # chain values for tonight are approximate). Seats are settled afterwards by _fewest_moves_tonight.
    FREE_TONIGHT = 0.6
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
                    gain = max(gain, 0.0) + (FREE_TONIGHT if d == first else 0.0) + EPS_FREE * (1 + m.expected(fac) / 100)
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
    _assign_fallbacks(book, slot_names, pool, games_by_pid, positions, out, day_assign)
    plan = Plan(out, ev, day_assign)
    if current and not _reseated and days:
        plan = _fewest_moves_tonight(plan, book, slot_names, pool, games_by_pid, positions, frozen, options, pinned,
                                     blocked, holds, current, days[-1])
    if _streams:
        _same_night_streams(plan, book, slot_names, pool, games_by_pid, positions, pinned, blocked)
    return plan


GAME_MIN = 160          # minutes from tip until a game is surely final (NBA games run ~2h15, OT more)
SWAP_MIN_GAIN = 0.5     # week points: a mid-night swap below this is priced and shown, not applied


def _ends_before(g1, g2) -> bool:
    """g1 is final before g2 tips, so g1's score is known in time to lock it or swap in g2's player."""
    from datetime import timedelta
    t1, t2 = getattr(g1, "tip", None), getattr(g2, "tip", None)
    if t1 is None or t2 is None or g1.date != g2.date or getattr(g2, "started", False):
        return False
    return t1 + timedelta(minutes=GAME_MIN) <= t2


def _restop(book, s, steps, slots):
    """Optimal-stopping value of slot s facing `steps`, with lock bars; a player's lock here also costs the slots
    where he plays later (delta), as in plan_week."""
    def delta(pid, g):
        k0 = _tipkey(g)
        d_ = 0.0
        for t, sp in enumerate(slots):
            if t == s or sp.frozen is not None or sp.keep:
                continue
            rest = [st for st in sp.seq if _tipkey(st.game) > k0]
            if not any(st.pid == pid for st in rest):
                continue
            base = sp.option or 0.0
            with_ = chain_value(book, rest)
            without = chain_value(book, [st for st in rest if st.pid != pid])
            d_ += max(0.0, max(base, with_ or 0.0) - max(base, without if without is not None else 0.0))
        return d_
    V, out = None, []
    for st in reversed(steps):
        m, fac = game_model(book, st.pid, st.game)
        dl = delta(st.pid, st.game)
        if V is None and dl <= 1e-12:
            V, th = m.expected(fac), None
        else:
            bar = (V or 0.0) + dl
            V, th = float(expected_max(m, bar, fac)[0]) - dl, bar
        out.insert(0, Step(st.pid, st.game, th))
    return V, out


def _same_night_streams(plan, book, slot_names, pool, games_by_pid, positions, pinned, blocked):
    """Two players in one slot on the same night: an unused player whose game is final before the slot's player
    tips starts first (lock him if he beats the bar, otherwise swap the late player in), or an unused player who
    tips after the slot's game is final goes in afterwards. The day-by-day assignment can't see this (one player per
    slot per day), so every such pair is priced here; worthwhile ones are applied, the best others are kept on
    plan.swaps so the email can show them (Dec 29 2026: "never overlook this option again")."""
    slots = plan.slots
    used = {(st.pid, st.game.date) for sp in slots for st in sp.seq}
    used |= {(sp.fallback[0], sp.fallback[1].date) for sp in slots if sp.fallback}
    pinned_pd = set(pinned)
    cands = []
    freed_cache = {}

    def freed(s, d):
        """Locking slot s tonight (date d) frees the games its later chain would have used (Dec 29 2026 trace: once
        Allen locks SG, Maxey's Wed/Fri games can go to UTIL; ignoring that put the bar at 51.9 instead of ~47.5).
        Each freed game goes, greedily, into the other slot where it adds most on that day (replacing that day's
        player, everyone else stays put); a slot's later days only count when it is still open after tonight.
        Returns (gain, {slot: new later steps})."""
        if (s, d) in freed_cache:
            return freed_cache[(s, d)]
        free = [st for st in slots[s].seq if st.game.date > d]
        open_p, later = {}, {}
        for t, sp in enumerate(slots):
            if t == s or sp.frozen is not None or sp.keep or sp.option is not None or sp.hold is not None:
                continue
            p_open = 1.0
            for st in sp.seq:
                if st.game.date > d:
                    break
                if st.threshold is None:
                    p_open = 0.0
                    break
                m_t, f_t = game_model(book, st.pid, st.game)
                p_open *= (1.0 - m_t.p_play) + m_t.p_play * float(np.mean(m_t.mu * f_t * m_t.R < st.threshold))
            if p_open > 1e-9:
                open_p[t] = p_open
                later[t] = [Step(st.pid, st.game, None) for st in sp.seq if st.game.date > d]
        val = {t: (_restop(book, t, later[t], slots)[0] or 0.0) for t in later}
        total, mods = 0.0, {}
        busy = {(st.pid, st.game.date) for t in later for st in later[t]}
        for _ in range(len(free)):
            best = None
            for st in free:
                if (st.pid, st.game.date) in busy:
                    continue
                for t in later:
                    if not eligible(slot_names[t], positions.get(st.pid)):
                        continue
                    seq = sorted([x for x in later[t] if x.game.date != st.game.date] + [Step(st.pid, st.game, None)],
                                 key=lambda x: _tipkey(x.game))
                    v_t, steps_t = _restop(book, t, seq, slots)
                    g = open_p[t] * ((v_t or 0.0) - val[t])
                    if g > 1e-9 and (best is None or g > best[0]):
                        best = (g, t, st, seq, v_t or 0.0, steps_t)
            if best is None:
                break
            g, t, st, seq, v_t, steps_t = best
            gone_ = [x for x in later[t] if x.game.date == st.game.date]
            busy -= {(x.pid, x.game.date) for x in gone_}
            busy.add((st.pid, st.game.date))
            later[t], val[t], mods[t] = seq, v_t, steps_t
            total += g
        freed_cache[(s, d)] = (total, mods)
        return freed_cache[(s, d)]
    for sp in slots:
        if sp.frozen is not None or sp.keep or sp.hold is not None or not sp.seq:
            continue
        s = sp.index
        base = sp.option or 0.0
        v_old, old_steps = _restop(book, s, sp.seq, slots)
        for i, st in enumerate(sp.seq):
            d = st.game.date
            if sum(1 for x in sp.seq if x.game.date == d) > 1:
                continue
            if s in blocked and d <= blocked[s]:
                continue
            for u in pool:
                if (u, d) in used or (u, d) in pinned_pd or not eligible(slot_names[s], positions.get(u)):
                    continue
                gu = next((g for g in games_by_pid.get(u, []) if g.date == d), None)
                if gu is None or getattr(gu, "started", False):
                    continue
                m, fac = game_model(book, u, gu)
                if m.expected(fac) <= 1e-9:
                    continue
                if _ends_before(gu, st.game) and (st.pid, d) not in pinned_pd:
                    pos, early, eg, late, lg = i, u, gu, st.pid, st.game
                elif _ends_before(st.game, gu):
                    pos, early, eg, late, lg = i + 1, st.pid, st.game, u, gu
                else:
                    continue
                new = sp.seq[:pos] + [Step(u, gu, None)] + sp.seq[pos:]
                v_new, steps = _restop(book, s, new, slots)
                k_e = next(k for k, x in enumerate(steps) if x.pid == early and x.game.date == d)
                sp_, fr_ = None, None
                if k_e == 0 and steps[k_e].threshold is not None:
                    # a lock costs the late player only what he can't earn in another slot. Each option's G is what
                    # he adds there IF the early player locks; a seat swap's cost is paid either way.
                    m_e, f_e = game_model(book, early, eg)
                    bar0 = steps[0].threshold
                    dl_e = bar0 - (_restop(book, s, steps[1:], slots)[0] or 0.0)
                    best_v = v_new
                    # either the late player takes another slot tonight (spill), or the days after tonight are
                    # re-planned with his (and the rest of this slot's) later games freed. Kept exclusive so the
                    # simulation follows exactly the priced policy.
                    F, alt = freed(s, d)
                    opts = [dict(G=F, none=True)] if F > 1e-9 else []     # freed games: the real consequence of a lock
                    opts += _spill(book, slots, slot_names, positions, pinned_pd, blocked, s, late, lg, steps)
                    for o in opts:
                        nb = bar0 - o["G"]
                        v_o = float(expected_max(m_e, nb, f_e)[0]) - dl_e + o["G"] - o.get("cost", 0.0)
                        if v_o > (best_v or 0.0) + 1e-9 or (o.get("none") and v_o >= (best_v or 0.0) - 1e-9):
                            best_v, sp_ = v_o, dict(o, bar=float(nb))
                    fr_ = None
                    if sp_ is not None:
                        steps[0] = Step(early, eg, sp_["bar"])
                        v_new = best_v
                        if sp_.get("none"):
                            fr_, sp_ = dict(F=F, mods=alt, date=d), None
                gain = max(base, v_new or 0.0) - max(base, v_old or 0.0)
                bar = steps[k_e].threshold
                cands.append(Swap(s, d, early, eg, late, lg, float(bar or 0.0), float(gain), spill=sp_, freed=fr_,
                                  steps=steps, old_steps=list(sp.seq)))
    cands.sort(key=lambda w: -w.gain)
    taken_sd, taken_u, keep, busy = set(), set(), [], set()

    def touched(w):
        k = {w.slot_index}
        if w.spill:
            k.add(w.spill["t"])
            if w.spill.get("reseat"):
                k.add(w.spill["reseat"]["b"])
        return {(x, w.date) for x in k}
    for w in cands:
        if (w.slot_index, w.date) in taken_sd:
            continue
        extra = w.early if w.late == next(st.pid for st in w.old_steps if st.game.date == w.date) else w.late
        if (extra, w.date) in taken_u:
            continue
        if w.gain >= SWAP_MIN_GAIN and not (touched(w) & busy):
            w.applied = True
            taken_u.add((extra, w.date))
            busy |= touched(w)
        taken_sd.add((w.slot_index, w.date))
        keep.append(w)
    applied = [w for w in keep if w.applied]
    if applied:
        before = Plan(list(slots), plan.ev, {d: dict(a) for d, a in plan.day_assign.items()}, list(plan.swaps))
        for w in applied:
            _apply(plan, w)
        plan.swaps = list(applied)
        from optimize.montecarlo import Draws, simulate_plan
        dr = Draws(book, 4000, 12345)
        if simulate_plan(plan, dr).mean() < simulate_plan(before, dr).mean():
            plan.slots, plan.day_assign, plan.ev = before.slots, before.day_assign, before.ev   # joint sim says no
            for w in applied:
                w.applied = False
    plan.swaps = [w for w in keep if w.applied or w.gain > -1e-9][:12]


def _spill(book, slots, slot_names, positions, pinned_pd, blocked, s, late, lg, steps_s):
    """If the early player in slot s is locked tonight, the late player can still play: in another slot t whose
    tonight player is first in t and is final before the late tip. At that point t's player T has scored x_T; the
    late player goes in (T's score is dropped) when x_T < W, the value of t with the late player tonight, else T is
    locked. Gain over not having that choice: G = E[max(X_T, W)] - E[max(X_T, C_t)] (C_t = t's value after T).
    The late player must have no games in slots other than s (so his later games are not double counted).
    Returns every option as dict(t, T, T_game, W, G, thr_L, later[, cost, reseat]); the caller picks the best (Dec 29 2026 recheck: Allen's bar fell
    from ~52 to ~37 once Maxey could take Claxton's slot)."""
    if any(st.pid == late for k, sp in enumerate(slots) if k != s for st in sp.seq):
        return []
    m_l, f_l = game_model(book, late, lg)
    opts = []

    def simple(k, sp):
        return (k != s and sp.frozen is None and not sp.keep and sp.hold is None and not sp.option and sp.seq
                and sp.seq[0].game.date == lg.date and sum(1 for x in sp.seq if x.game.date == lg.date) == 1
                and (sp.seq[0].pid, lg.date) not in pinned_pd and not (k in blocked and lg.date <= blocked[k]))

    def gain_into(t, T, later, base_t):
        C = chain_value(book, later)
        W = float(expected_max(m_l, C, f_l)[0]) if C is not None else m_l.expected(f_l)
        W = max(W, base_t)
        m_t, f_t = game_model(book, T.pid, T.game)
        keep_t = float(expected_max(m_t, C, f_t)[0]) if C is not None else m_t.expected(f_t)
        return float(expected_max(m_t, W, f_t)[0]) - max(keep_t, base_t), W, C

    for t, sp in enumerate(slots):
        if t == s or sp.frozen is not None or sp.keep or sp.hold is not None or not sp.seq:
            continue
        if not eligible(slot_names[t], positions.get(late)) or (t in blocked and lg.date <= blocked[t]):
            continue
        T = sp.seq[0]
        if T.game.date != lg.date or sum(1 for x in sp.seq if x.game.date == lg.date) > 1:
            continue
        later = [Step(x.pid, x.game, x.threshold) for x in sp.seq[1:]]
        if _ends_before(T.game, lg):
            G, W, C = gain_into(t, T, later, sp.option or 0.0)
            if G > 1e-9:
                opts.append(dict(t=t, T=T.pid, T_game=T.game, W=W, G=G, thr_L=C, later=later))
            continue
        # T's game runs past the late tip: swap tonight's seats with an early player in another slot b (each keeps
        # his slot's later chain), so the late player has somewhere to go (Dec 29 recheck: Claxton to UTIL, Bam to F)
        if not simple(t, sp):
            continue
        for b, sb in enumerate(slots):
            if b == t or not simple(b, sb):
                continue
            Tb = sb.seq[0]
            if not _ends_before(Tb.game, lg) or not eligible(slot_names[t], positions.get(Tb.pid)) \
                    or not eligible(slot_names[b], positions.get(T.pid)):
                continue
            v_t, _ = _restop(book, t, sp.seq, slots)
            v_b, _ = _restop(book, b, sb.seq, slots)
            v_t2, st_t = _restop(book, t, [Step(Tb.pid, Tb.game, None)] + sp.seq[1:], slots)
            v_b2, st_b = _restop(book, b, [Step(T.pid, T.game, None)] + sb.seq[1:], slots)
            cost = (v_t or 0.0) + (v_b or 0.0) - (v_t2 or 0.0) - (v_b2 or 0.0)
            G, W, C = gain_into(t, Tb, later, 0.0)
            if G > 1e-9:
                opts.append(dict(t=t, T=Tb.pid, T_game=Tb.game, W=W, G=G, cost=cost, thr_L=C, later=later,
                                 reseat=dict(b=b, t_steps=st_t, b_steps=st_b, t_old=list(sp.seq), b_old=list(sb.seq),
                                             into_t=Tb.pid, into_b=T.pid)))
    return opts


def _apply(plan, w):
    """Put swap w into the plan: the slot gets both games that night; the early player is who sits there at tip."""
    import copy
    sp = copy.copy(plan.slots[w.slot_index])
    sp.seq = list(w.steps)
    sp.value = sp.value + w.gain
    plan.slots[w.slot_index] = sp
    plan.ev += w.gain
    plan.day_assign.setdefault(w.date, {})[w.slot_index] = w.early
    rs = (w.spill or {}).get("reseat")
    if rs:                            # seats swapped tonight so the late player has a slot if the early one locks
        for k, steps, who in ((w.spill["t"], rs["t_steps"], rs["into_t"]), (rs["b"], rs["b_steps"], rs["into_b"])):
            x = copy.copy(plan.slots[k])
            x.seq = list(steps)
            plan.slots[k] = x
            plan.day_assign.setdefault(w.date, {})[k] = who


def with_swap(plan, w):
    """A copy of the plan with swap w applied (to price a swap the plan didn't take)."""
    import copy
    w2 = copy.copy(w)
    w2.applied = True
    p = Plan(list(plan.slots), plan.ev, {d: dict(a) for d, a in plan.day_assign.items()},
             [x for x in plan.swaps if x is not w] + [w2])
    _apply(p, w2)
    return p


def without_swap(plan, w):
    """A copy of the plan with applied swap w taken out (to price what it adds)."""
    import copy
    p = Plan(list(plan.slots), plan.ev, {d: dict(a) for d, a in plan.day_assign.items()},
             [x for x in plan.swaps if x is not w])
    sp = copy.copy(p.slots[w.slot_index])
    sp.seq = list(w.old_steps)
    sp.value -= w.gain
    p.slots[w.slot_index] = sp
    p.ev -= w.gain
    first = next((st.pid for st in w.old_steps if st.game.date == w.date), None)
    if first:
        p.day_assign.setdefault(w.date, {})[w.slot_index] = first
    rs = (w.spill or {}).get("reseat")
    if rs:
        for k, steps in ((w.spill["t"], rs["t_old"]), (rs["b"], rs["b_old"])):
            x = copy.copy(p.slots[k])
            x.seq = list(steps)
            p.slots[k] = x
            p.day_assign.setdefault(w.date, {})[k] = steps[0].pid
    return p



def _assign_fallbacks(book, slot_names, pool, games_by_pid, positions, out, day_assign, claimed=None):
    # "wait for news": if the last player in a slot is questionable, his status is known before tip; if he is
    # ruled out (DNP = 0, nothing forfeited) the slot can take an unused player whose game is later.
    # Each (player, game) backs up at most one slot.
    used_on = {}
    for d, a in day_assign.items():
        for s_, p_ in a.items():
            used_on.setdefault(p_, set()).add(d)
    claimed = set() if claimed is None else claimed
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


def _policy_value(book, steps):
    """Expected value of a slot that follows `steps` with their stored lock bars (last step: whatever he scores)."""
    V = None
    for st in reversed(steps):
        m, fac = game_model(book, st.pid, st.game)
        x = m.mu * fac * m.R
        if V is None or st.threshold is None:
            V = m.expected(fac)
        else:
            hit = x >= st.threshold
            V = m.p_play * float(np.mean(np.where(hit, x, V))) + (1 - m.p_play) * V
    return V


def _fewest_moves_tonight(plan, book, slot_names, pool, games_by_pid, positions, frozen, options, pinned, blocked,
                          holds, current, first):
    """WHO plays tonight comes from the plan; WHERE is re-seated with the fewest moves, and the later-day chains
    (built first, with arbitrary slot labels) are re-matched to slots around those seats. A later chain is just a
    schedule of who plays later; it can live in any slot all its players fit. Kept unless it costs > MAX_COST."""
    MAX_COST = 1.0                     # week points (~0.5pp win): a seat move must be worth at least this
    tonight = plan.day_assign.get(first, {})
    fixed = set(frozen) | set(options) | set(blocked) | {s for (p, d), s in pinned.items() if d == first}
    free = [k for k in range(len(slot_names)) if k not in fixed]
    movers = [p for k, p in tonight.items() if k in free]
    if not movers or len(free) < 2:
        return plan
    cost = np.full((len(movers), len(free)), 1e6)
    for i, p in enumerate(movers):
        for j, k in enumerate(free):
            if eligible(slot_names[k], positions.get(p)):
                cost[i, j] = 0.0 if current.get(p) == k else 1.0
    r, c = linear_sum_assignment(cost)
    if cost[r, c].max() >= 1e6:
        return plan
    seat_of = {free[j]: movers[i] for i, j in zip(r, c)}
    tstep = {st.pid: st for k in free for st in plan.slots[k].seq if st.game.date == first}
    later = {k: [st for st in plan.slots[k].seq if st.game.date > first] for k in free}
    cont = {k: (_policy_value(book, later[k]) if later[k] else None) for k in free}

    def delta(pid, k):
        d_ = 0.0
        for j in free:
            if j != k and cont[j] is not None and any(st.pid == pid for st in later[j]):
                rest = chain_value(book, [st for st in later[j] if st.pid != pid])
                d_ += max(0.0, cont[j] - (rest or 0.0))
        return d_

    W = np.full((len(free), len(free)), NEG)          # chain (by its old slot) -> seat
    bars = {}
    for a, k in enumerate(free):
        members = {st.pid for st in later[k]}
        for b, s in enumerate(free):
            if not all(eligible(slot_names[s], positions.get(p_)) for p_ in members):
                continue
            t = seat_of.get(s)
            if t is None:
                W[a, b] = cont[k] or 0.0
                continue
            m, fac = game_model(book, t, tstep[t].game)
            dl = delta(t, k)
            if cont[k] is None and dl <= 1e-12:
                W[a, b], bars[(k, s)] = m.expected(fac), None
            else:
                bar = (cont[k] or 0.0) + dl
                W[a, b], bars[(k, s)] = float(expected_max(m, bar, fac)[0]) - dl, bar
    ra, cb = linear_sum_assignment(W, maximize=True)
    if W[ra, cb].min() <= NEG / 2:
        return plan
    out = list(plan.slots)
    for a, b in zip(ra, cb):
        k, s = free[a], free[b]
        sp = SlotPlan(s, slot_names[s])
        t = seat_of.get(s)
        sp.seq = ([Step(t, tstep[t].game, bars[(k, s)])] if t else []) + list(later[k])
        sp.value = float(W[a, b])
        out[s] = sp
    day_assign = {}
    for sp in out:
        for st in sp.seq:
            day_assign.setdefault(st.game.date, {})[sp.index] = st.pid
    for sp in out:
        sp.fallback = None if sp.index in free else sp.fallback
    taken_fb = {(sp.fallback[0], sp.fallback[1].date) for sp in out if sp.index not in free and sp.fallback}
    _assign_fallbacks(book, slot_names, pool, games_by_pid, positions,
                      [sp for sp in out if sp.index in free], day_assign, taken_fb)
    ev = sum(sp.value for sp in out)
    alt = Plan(out, ev, day_assign)
    # judge on the joint simulation (same paths), which prices cross-slot locks exactly
    from optimize.montecarlo import Draws, simulate_plan
    d = Draws(book, 4000, 12345)
    if simulate_plan(alt, d).mean() < simulate_plan(plan, d).mean() - MAX_COST:
        return plan
    return alt
