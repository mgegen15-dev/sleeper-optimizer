"""Lock-in rules, lock inference from matchup data, and the single-slot optimal-stopping solution.

Optimal stopping (backward induction) for one slot facing games X_1..X_n in time order:
    V_n = E[X_n]                    (the last game is forced: you get whatever it is, DNP = 0)
    V_k = E[max(X_k, V_{k+1})]      (after seeing X_k, lock it if X_k >= V_{k+1}, else ride on)
So the lock threshold for game k is V_{k+1}: the value of continuing. It's an American option on
the player's next games: you exercise (lock) when today's payoff beats the continuation value.
"""
from __future__ import annotations

from datetime import timedelta

from dataclasses import dataclass, field
from types import SimpleNamespace

from model.distributions import ModelBook, expected_max

ELIG = {"PG": {"PG"}, "SG": {"SG"}, "SF": {"SF"}, "PF": {"PF"}, "C": {"C"},
        "G": {"PG", "SG"}, "F": {"SF", "PF"}, "UTIL": None}


def eligible(slot: str, fantasy_positions) -> bool:
    allowed = ELIG.get(slot)
    return allowed is None or bool(allowed & set(fantasy_positions or []))


def backward_induction(dists):
    """dists: list of (PlayerModel, opp_factor) in time order.
    Returns (V, thresholds): V[k] = value before game k; thresholds[k] = V[k+1] (None for last)."""
    n = len(dists)
    if n == 0:
        return [], []
    V = [0.0] * n
    m, f = dists[-1]
    V[-1] = m.expected(f)
    for k in range(n - 2, -1, -1):
        m, f = dists[k]
        V[k] = float(expected_max(m, V[k + 1], f)[0])
    return V, [V[k + 1] for k in range(n - 1)] + [None]


@dataclass
class SlotState:
    index: int
    slot: str
    pid: str | None
    x: float | None = None        # value currently counting (option to keep), None if nothing counts
    locked: bool = False
    open_decision: bool = False   # has a finished game counting AND a future game: lock-or-ride call
    done: bool = False            # occupant has no games left this week
    games_this_week: list = field(default_factory=list)
    next_game: object = None
    in_progress: object = None
    pending: bool = False         # a later game is final but its stat lines aren't posted yet
    lock_source: str = ""         # "inferred" | "reported" | "sleeper"
    lockable: bool = True         # False: the counting game is ineligible for lock-in (benched since it began)
    conflict: str = ""            # reported lock contradicted by API evidence
    note: str = ""
    feed_overruled: bool = False  # x is his latest game although Sleeper's served scoreboard copy shows another score


def slot_score(snap, rid, week, index, pid, sp, mine) -> tuple[float, bool]:
    """(score credited to this slot, True if it overrules the scoreboard copy we were served).
    The public scoreboard feed serves stale copies at random, sometimes in the majority (Dec 26 2026: 3 of 5 copies
    showed a starter's previous game, and the email told the user to bench him on that number). So for a player the
    lock map shows as NOT locked:
      1. the feed shows one of his EARLIER games this week, but our lineup looks prove he was starting at his latest
         game's tip -> that latest game's stat line is the score (a number matching no stat line is newer, not stale);
      2. else any live copy credits his latest game -> that game (a stale copy can't know a newer score);
      3. else the score every live copy agrees on, else the served copy.
    Locked players keep the feed's value here; apply_api then scores them from the locked game."""
    from optimize.scorecheck import TOL, slot_values, unanimous
    u = unanimous(snap, week, index, pid)
    fallback = float(u) if u is not None else sp
    api_map = (getattr(snap, "api_locks", None) or {}).get(rid)
    if api_map is None or pid in api_map:
        return fallback, False
    logs = sorted((g for g in snap.logs.get(pid, []) if g.week == week), key=lambda g: g.date)
    if not logs:
        return fallback, False
    latest = logs[-1]
    team = snap.players.get(pid, {}).get("team")
    game = next((g for g in (snap.week_games(team, week) if team else []) if g.date == latest.date), None)
    credited = any(abs(v - latest.fp) <= TOL for v in slot_values(snap, week, index, pid))
    proven = game is not None and game.final and played_as_starter(_looks(snap, rid, mine), pid, game) is True
    stale = any(abs(g.fp - fallback) <= TOL for g in logs[:-1])
    if credited or (proven and stale):
        return float(latest.fp), abs(latest.fp - sp) > TOL
    return fallback, False


def _looks(snap, rid, mine):
    """Our recorded looks at this roster's starters, in the shape played_as_starter() reads."""
    if mine:
        return snap
    obs, spans = (getattr(snap, "opp_looks", None) or {}).get(rid, ([], []))
    return SimpleNamespace(lineup_obs=obs, lineup_spans=spans, now=snap.now)


def infer_slots(snap, rid: int, week: int | None = None, reported: dict | None = None,
                my_rid: int | None = None) -> list[SlotState]:
    """Infer each starting slot's lock state from matchup data (the API has no lock field).
    Rule: starters_points equals an earlier game's FP although a later game of his team is final
    -> that earlier game was locked, unless he was benched at every such later game's tip (bench games
    don't count, so the earlier score is still counting, unlocked). Equal to the latest game with a
    future game pending -> open call."""
    W = week or snap.week
    mine = rid == obs_owner(snap, my_rid)     # lineup_obs only records OUR starters: other rosters can't use it
    m = snap.matchup(rid, W)
    slots = [s for s in snap.league["roster_positions"] if s != "BN"]
    out = []
    for i, slot in enumerate(slots):
        pid = (m["starters"][i] if m and i < len(m["starters"]) else None)
        pid = None if pid in (None, "0", 0) else str(pid)
        st = SlotState(i, slot, pid)
        if not pid:
            out.append(st)
            continue
        sp = float((m.get("starters_points") or [0] * len(slots))[i] or 0)
        if W == snap.week:
            sp, st.feed_overruled = slot_score(snap, rid, W, i, pid, sp, mine)
        team = snap.players.get(pid, {}).get("team")
        tg = snap.week_games(team, W) if team else []
        logs = [g for g in snap.logs.get(pid, []) if g.week == W]
        st.games_this_week = logs
        future = [g for g in tg if not g.started]
        st.in_progress = next((g for g in tg if g.started and not g.final), None)
        st.next_game = future[0] if future else None
        st.done = not future and st.in_progress is None
        inel = (getattr(snap, "ineligible", None) or {}).get(pid)
        match = match_counting_game(snap, pid, logs, tg, sp, mine and W == snap.week, inel)
        if match is not None and sp > 0:
            later = [g for g in tg if g.final and g.date > match.date]
            posted = [g for g in later if (team, g.date) in snap.stat_dates]
            if later and len(posted) < len(later):
                st.pending, st.x, st.note = True, sp, "stats pending"
            elif later and mine and all(benched_at_tip_proven(snap, pid, g, inel) for g in later):
                # benched at every later tip: those games didn't count, so the earlier one still does (not
                # locked); benched after its tip, it can no longer be locked either
                st.x, st.lockable = sp, False
                st.open_decision = not st.done and st.in_progress is None
                st.note = f"counting {match.date}, not lockable (benched for {', '.join(g.date for g in later)})"
            elif later:
                st.locked, st.x, st.note, st.lock_source = True, sp, f"locked {match.date}", "inferred"
                weak = [g.date for g in later if mine and benched_at_tip(snap, pid, g)]
                if weak:
                    # a look moments before tip is weak evidence: the user may have moved him in after it (and a
                    # started later game would have replaced Sleeper's credited score unless this one was locked)
                    st.note += (f" (inferred; our pre-tip look had him benched for {', '.join(weak)} - not proof, he "
                                f"may have been moved in before tip)")
            else:
                st.x = sp
                st.open_decision = not st.done and st.in_progress is None
                st.note = f"counting {match.date}"
        elif sp > 0:
            # Sleeper counts a score we can't tie to a stat line (line late/corrected, feeds out of step): it is
            # still his counting score. Dropping it would make the slot look free ("nothing to lose"). A game in
            # progress doesn't hide it either: until that game ends, Sleeper's number is what the slot holds.
            st.x = sp
            if st.in_progress is not None:
                st.note = f"game in progress; counting {sp:.1f} (no matching stat line yet)"
            else:
                st.open_decision = not st.done
                st.note = "counting (no matching stat line yet)"
        elif st.in_progress is not None:
            st.note = "game in progress"
        api = (getattr(snap, "api_locks", None) or {}).get(rid) if getattr(snap, "api_locks", None) is not None and W == snap.week else None
        if api is not None:
            apply_api(snap, st, api.get(pid), tg, logs, sp, mine)
            if reported and pid in reported and not st.locked:
                st.conflict = f"{snap.pname(pid)}: you reported a lock but Sleeper shows none; using Sleeper."
        elif reported and pid in reported:
            apply_reported(snap, st, reported[pid], sp)
        # a counting score is real only if that game was played while he was a STARTER (bench games never count).
        # Sleeper's credited starters_points is authoritative: our own lineup looks never delete a score Sleeper
        # credits (Dec 18 2026: a look 6 min before tip had him benched, the user moved him in before tip, Sleeper
        # credited 35 and the engine dropped it). Only with nothing credited do our looks explain a bench game.
        if st.x is not None and not st.locked and match is not None and W == snap.week and mine:
            g0 = next((g for g in tg if g.date == match.date), None)
            started_in = played_as_starter(snap, pid, g0)
            if started_in is False and sp > 0:
                why = ("our last look before tip had him benched" if g0 is not None and benched_at_tip(snap, pid, g0)
                       else "our looks had him on the bench around that game")
                st.note += f"; Sleeper credits this; {why} - trusting Sleeper"
            elif started_in is False:
                st.x, st.open_decision, st.lockable = None, False, False
                st.note = f"{match.date} game was played on the bench (doesn't count)"
            elif started_in is None:
                st.note += f"; no lineup record at {match.date} tip, assumed counted"
        elif (st.x is None and sp <= 0 and not st.locked and st.in_progress is None and W == snap.week and mine
              and logs):
            # nothing credited: if our looks show his latest game was a bench game, say so
            g0 = next((g for g in tg if g.date == logs[-1].date and g.final), None)
            if g0 is not None and played_as_starter(snap, pid, g0) is False:
                st.open_decision, st.lockable = False, False
                st.note = f"{g0.date} game was played on the bench (doesn't count)"
        if inel and not st.locked and st.x is not None and match is not None:
            gid = next((str(g.game_id) for g in tg if g.date == match.date), None)
            if "*" in inel or gid in inel:
                st.lockable = False
                st.note = f"not lockable ({match.date} game: benched since it began)"
        out.append(st)
    if reported:
        starters = {s.pid for s in out}
        for pid in reported:
            if pid not in starters:
                out[0].conflict += f" {snap.pname(pid)} reported locked but is not in a starting slot (ignored)."
    return out


def obs_owner(snap, my_rid=None):
    """Roster whose starters snap.lineup_obs records (always ours). Explicit my_rid / snap.my_rid first; else the
    one roster holding the most observed starters (rosters are disjoint, so a dropped player can't flip it);
    None if there are no observations or it's a tie: then no roster gets the observation-based checks."""
    rid = my_rid if my_rid is not None else getattr(snap, "my_rid", None)
    if rid is not None:
        return rid
    seen = set().union(*(s for _, s in getattr(snap, "lineup_obs", None) or []))
    hits = sorted(((len(seen & set(map(str, r.get("players") or []))), r["roster_id"])
                   for r in snap.rosters or []), reverse=True)
    if not hits or hits[0][0] == 0 or (len(hits) > 1 and hits[1][0] == hits[0][0]):
        return None
    return hits[0][1]


# A lineup look counts as "where he sat at tip" only if it is this close to the tip. Dec 16 2026: a 5 PM look had
# a player benched (listed Out); the user started him before his 7 PM tip, he scored 38 and it counted, but the
# engine called it a bench game and told the user to sit him "with no score to lose".
OBS_MAX_GAP = timedelta(minutes=30)


def lineup_at_tip(snap, tip):
    """Starters known to be in place at `tip`: a recorded lineup first seen before tip and still seen unchanged at a
    run after tip. None if no span covers the tip."""
    for t0, t1, s in getattr(snap, "lineup_spans", None) or []:
        if t0 <= tip <= t1:
            return s
    return None


def played_as_starter(snap, pid, game):
    """True / False from our lineup observations around that game's tip; None if we can't tell.
    - an observation before tip shows him starting and none after shows him benched -> True
    - the last observation before tip, or any after it, shows him on the bench -> False
    - no observation before tip: if our FIRST observation (after tip) already has him on the bench -> False,
      if he is starting in every observation -> None (assumed counted, flagged)"""
    obs = getattr(snap, "lineup_obs", None) or []
    if game is None or not obs:
        return None
    if game.tip is None:
        # Older games have no tip time (the loader only fetches tips from yesterday on). A daytime look can't say
        # where he sat at an evening tip, so only a bench sighting after the latest plausible tip is evidence.
        from datetime import datetime, time as dtime
        late = datetime.combine(datetime.fromisoformat(game.date).date(), dtime(22, 30), tzinfo=snap.now.tzinfo)
        return False if any(pid not in s for t, s in obs if t > late) else None
    at_tip = lineup_at_tip(snap, game.tip)
    after = [s for t, s in obs if t > game.tip]
    if at_tip is not None:
        return pid in at_tip and all(pid in s for s in after)
    before = [(t, s) for t, s in obs if t <= game.tip]
    if before and game.tip - before[-1][0] <= OBS_MAX_GAP:
        return pid in before[-1][1] and all(pid in s for s in after)
    # last look before tip is too old to say where he sat at tip (lineups change in between): judge from after
    if after and pid not in after[0]:
        return False
    return None if all(pid in s for s in after) else False


def match_counting_game(snap, pid, logs, tg, sp, use_obs: bool, inel=None):
    """The stat line Sleeper's starters_points (sp) comes from. Several games can match the same FP: prefer the
    latest one we can't prove he sat for at tip (an earlier counted game beats a later proven bench game)."""
    cands = [lg for lg in logs or [] if abs(lg.fp - sp) < 0.01]
    if len(cands) > 1 and use_obs:
        games = {g.date: g for g in tg}
        ok = [lg for lg in cands if not (lg.date in games and benched_at_tip_proven(snap, pid, games[lg.date], inel))]
        if ok:
            return ok[-1]
    return cands[-1] if cands else None


def benched_at_tip_proven(snap, pid, game, inel=None) -> bool:
    """Strong evidence he sat for that game's tip: a recorded lineup spanning the tip without him, the game in the
    `ineligible` map (seen off the lineup after it began), or a bench look just before tip confirmed by a bench
    look after it. A bench look minutes before tip alone is weak: the user may move him in before tip (and does,
    when our email tells him to)."""
    if game is None or game.tip is None:
        return False
    if inel and ("*" in inel or str(game.game_id) in inel) and benched_at_tip(snap, pid, game):
        return True
    at_tip = lineup_at_tip(snap, game.tip)
    if at_tip is not None:
        return pid not in at_tip
    if not benched_at_tip(snap, pid, game):
        return False
    after = [s for t, s in getattr(snap, "lineup_obs", None) or [] if t > game.tip]
    return bool(after) and pid not in after[0]


def benched_at_tip(snap, pid, game) -> bool:
    """Our last lineup observation before that game's tip has him on the bench. Narrower than
    played_as_starter() is False: a move to the bench AFTER tip doesn't stop that game counting (it only
    costs lock eligibility), so it is no evidence against a lock of an earlier game."""
    obs = getattr(snap, "lineup_obs", None) or []
    if game.tip is None:
        return False
    at_tip = lineup_at_tip(snap, game.tip)
    if at_tip is not None:
        return pid not in at_tip
    before = [(t, s) for t, s in obs if t <= game.tip]
    return bool(before) and game.tip - before[-1][0] <= OBS_MAX_GAP and pid not in before[-1][1]


def apply_api(snap, st: SlotState, game_id, tg, logs, api_points: float, mine: bool = False):
    """Sleeper's own lock map is authoritative: present -> locked to that game; absent -> unlocked."""
    if game_id:
        g = next((x for x in tg if str(x.game_id) == str(game_id)), None)
        lg = next((x for x in logs if g is not None and x.date == g.date), None)
        st.locked, st.open_decision, st.lock_source = True, False, "sleeper"
        # The lock map is the truth for a locked slot: its game's stat line is the score. Sleeper's public scoreboard
        # feed sometimes ignores a lock and shows the player's latest started game instead (Dec 20 forensics: every
        # copy value was exactly either the lock game or the latest game, only for injury-tagged players; the copies
        # flip per request and can even all agree on the lock-unaware number). Never let the feed override the lock.
        st.x = lg.fp if lg else api_points
        from optimize.scorecheck import unanimous
        u = unanimous(snap, snap.week, st.index, st.pid)
        if u is not None and abs(u - st.x) > 0.05:
            st.note = (f"locked {g.date if g else game_id} (Sleeper); Sleeper's scoreboard feed shows {u:.1f} "
                       f"(ignores the lock) - using the locked game's {st.x:.1f}")
            return
        st.note = f"locked {g.date if g else game_id} (Sleeper)"
        return
    if st.locked:            # inference said locked, Sleeper says not: the counting game was the last one he
        st.locked = False    # played while in the slot; it stays an open call while he has games left
        st.lock_source = ""
        st.open_decision = st.x is not None and not st.done and st.in_progress is None
        st.note = "not locked (Sleeper)"
        # still counting an earlier game after a later final one: a bench game in between explains it, and then
        # the earlier game is no longer lockable. Only our lineup observations can show that (else: feed lag?)
        g0 = next((g for g in reversed(logs) if st.x is not None and abs(g.fp - st.x) < 0.01), None)
        later = [g for g in tg if g0 is not None and g.final and g.date > g0.date]
        if mine and any(benched_at_tip(snap, st.pid, g) for g in later):
            st.lockable = False
            st.note = f"not locked (Sleeper); not lockable (benched for a game after {g0.date})"


def apply_reported(snap, st: SlotState, rec: dict, api_points: float):
    """Merge a lock you reported with what the API shows. API evidence wins on conflict."""
    score = float(rec.get("score") or 0)
    name = snap.pname(st.pid)
    if st.locked:
        if abs((st.x or 0) - score) > 0.01:
            st.conflict = f"{name}: you reported a lock at {score:.1f} but the API shows {st.x:.1f} locked; using the API."
        else:
            st.lock_source = "reported"
        return
    if st.x is not None and abs(st.x - score) < 0.01:
        st.locked, st.open_decision, st.lock_source = True, False, "reported"
        st.note = f"locked {rec.get('date', '')} (reported)"
    elif st.x is None or st.pending or api_points == 0:
        st.locked, st.open_decision, st.x, st.lock_source = True, False, score, "reported"
        st.note = f"locked {rec.get('date', '')} (reported; API not showing it yet)"
    else:
        st.conflict = (f"{name}: you reported a lock at {score:.1f} ({rec.get('date', '')}) but the API is counting "
                       f"{st.x:.1f} from a later game; using the API.")


def single_slot_value(book: ModelBook, pid: str, games) -> tuple[float, list]:
    """Value of one player alone in a slot over his remaining games (used for proxies/backtest)."""
    from data.news import game_model
    d = [game_model(book, pid, g) for g in games]
    V, thr = backward_induction(d)
    return (V[0] if V else 0.0), thr
