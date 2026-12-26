"""Independent backstop: the engine's counting score per starting slot must agree with Sleeper's own credited score.

Dec 19 2026: the engine set a starter's counting score to None (it trusted its own stale lineup look) while Sleeper
credited him 35 in that slot. The email told the user to bench him "no counting score on record", which would have
thrown the 35 away. Whatever the root cause, any such disagreement is caught here before an email goes out: the
email leads with a SCORE CHECK FAILED line and every bench / sit / DON'T card for that player is held. Planning is
never changed here; only what the email tells the user to do about the flagged player.

Never print names or scores from this module (CI logs are public).
"""
from __future__ import annotations

TOL = 0.05


def _sleeper_row(snap, rid, week):
    m = (snap.matchup(rid, week) if hasattr(snap, "matchup") else None) or {}
    return [None if p in (None, "0", 0) else str(p) for p in (m.get("starters") or [])], list(m.get("starters_points") or [])


def sleeper_points(snap, rid, pid, week=None, index=None):
    """Sleeper's credited score for `pid` in his starting slot (float), or None if he isn't in Sleeper's starters."""
    starters, pts = _sleeper_row(snap, rid, week or snap.week)
    i = starters.index(str(pid)) if pid is not None and str(pid) in starters else index
    if i is None or i >= len(starters) or starters[i] != (str(pid) if pid is not None else None):
        return None
    return float(pts[i] or 0) if i < len(pts) else 0.0


def slot_values(snap, week, index, pid) -> list:
    """Every live copy's credited score for this slot in this run (may be empty)."""
    meta = (getattr(snap, "matchup_meta", None) or {}).get(int(week)) if week is not None else None
    return list(((meta or {}).get("slot_values") or {}).get(f"{index}:{pid}") or [])


def unanimous(snap, week, index, pid, min_copies=3):
    """Sleeper's score for this slot if EVERY live copy of this run agrees on it (at least `min_copies`), else None."""
    meta = (getattr(snap, "matchup_meta", None) or {}).get(int(week)) if week is not None else None
    vals = ((meta or {}).get("slot_values") or {}).get(f"{index}:{pid}") or []
    if len(vals) >= min_copies and max(vals) - min(vals) <= TOL:
        return vals[0]
    return None


def _live(snap, st, week):
    if getattr(st, "in_progress", None) is not None:
        return True
    team = (snap.players.get(st.pid) or {}).get("team")
    return any(g.started and not g.final for g in (snap.week_games(team, week) if team else []))


def cross_check(snap, states, rid, week) -> list[dict]:
    """Compare the engine's counting score (SlotState.x) with Sleeper's starters_points for every starting slot of
    roster `rid`. Flags:
      - Sleeper credits > 0 and the engine has None, or the two differ by more than TOL;
      - the engine claims a score > 0 that Sleeper shows as 0 and none of his games is in progress.
    A slot whose game is in progress with no engine score is not flagged: Sleeper's number is then the live game,
    which the engine deliberately leaves out of x (the email already says benching him forfeits it).
    Returns [dict(pid, slot, index, engine, sleeper, reason)]; empty slots are skipped."""
    # Only a majority copy is a fair referee: when Sleeper's copies flap (5 versions in 5 requests), any single
    # copy's numbers can be wrong, including for locked slots (Dec 19 false alarm).
    meta = (getattr(snap, "matchup_meta", None) or {}).get(int(week)) if week is not None else None
    trusted_copy = meta is None or (not meta.get("uncertain") and meta.get("how") in ("majority", "plain request", "per-team majority"))
    out = []
    for st in states:
        if not st.pid:
            continue
        # a slot in Sleeper's lock map is scored from the locked game; the public scoreboard feed is known to ignore
        # locks at random (Dec 20), so it is no referee for those slots
        if getattr(st, "lock_source", "") == "sleeper":
            continue
        # scored from his latest game's stat line because the served scoreboard copy is stale: that copy is no referee
        if getattr(st, "feed_overruled", False):
            continue
        # a value every live copy agrees on is a fair referee even when the copies flap elsewhere
        sp = unanimous(snap, week, st.index, st.pid)
        if sp is None:
            if not trusted_copy:
                continue
            sp = sleeper_points(snap, rid, st.pid, week, index=st.index)
        if sp is None:
            sp = 0.0                     # Sleeper doesn't start him in any slot: it credits him nothing
        x = st.x
        live = _live(snap, st, week)
        reason = None
        if sp > 0 and x is None and not live:
            reason = "engine has no score"
        elif sp > 0 and x is not None and abs(x - sp) > TOL:
            reason = "values differ"
        elif x is not None and x > 0 and sp == 0 and not live:
            reason = "Sleeper shows 0"
        if reason:
            out.append(dict(pid=st.pid, slot=st.slot, index=st.index, engine=x, sleeper=sp, reason=reason))
    return out


def _fmt(v):
    return "no score" if v is None else f"{v:.1f}"


def warning(name, mm) -> str:
    return (f"SCORE CHECK FAILED: engine has {_fmt(mm['engine'])} for {name} ({mm['slot']}), Sleeper credits "
            f"{_fmt(mm['sleeper'])} - don't bench him until this is fixed")


def _mentions(text, name):
    return bool(text) and name in text


def apply(ctx, snap, mismatches) -> None:
    """Mutates ctx: score_check warnings (rendered first in the email), and holds every move card, DON'T line,
    lineup swap and BENCH / SIT TONIGHT row for a flagged player. Tonight's lineup itself is never edited."""
    ctx["score_mismatches"] = [dict(m) for m in mismatches]
    if not mismatches:
        return
    names = {m["pid"]: snap.pname(m["pid"]) for m in mismatches}
    ctx["score_check"] = [warning(names[m["pid"]], m) for m in mismatches]
    held_note = lambda n: f"Held: any move that benches {n} waits until the score check above is fixed. Keep him in."
    for pid, name in names.items():
        cards = ctx.get("move_cards") or []
        keep = [c for c in cards if not (_mentions(c.get("text"), name) or c.get("out") == name)]
        if len(keep) != len(cards):
            keep.append(dict(text=held_note(name), dpwin=None, kind="held", player=name))
            ctx["move_cards"] = keep
        dont = ctx.get("dont") or []
        dkeep = [d for d in dont if not _mentions(d, name)]
        if len(dkeep) != len(dont):
            ctx["dont"] = dkeep + [f"bench {name}: held until the score check above is fixed"]
        for r in ctx.get("lineup") or []:
            if r.get("was") == name:
                r["held"] = f"HELD: score check failed, keep {name} in"
        if name in (ctx.get("bench_tonight") or []):
            ctx["bench_tonight"] = [f"{n} (HELD: keep in)" if n == name else n for n in ctx["bench_tonight"]]
        for row in ctx.get("players") or []:
            if row.get("name") == name and row.get("pill") in ("BENCH", "SIT TONIGHT"):
                m = next(x for x in mismatches if x["pid"] == pid)
                row["pill"] = "HELD"
                row["pts"] = m["sleeper"]
                row["reason"] = (f"Held: engine has {_fmt(m['engine'])}, Sleeper credits {_fmt(m['sleeper'])}. "
                                 "Don't bench him until this is fixed.")
                row.pop("why_not_pull", None)
