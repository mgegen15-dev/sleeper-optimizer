"""Lock-in eligibility: a game's score can be locked only if the player was in a starting slot when that
game began AND has not been moved to the bench since (Sleeper: "Player was not in starting lineup OR was
moved to bench since game began"). The API exposes no field for this, so we:
  1. record the starters we observe on every run (state lineup_obs, per week);
  2. mark a started game ineligible if the player was seen OFF the starting lineup at any run after it tipped
     (or the first observation after its tip already shows him benched);
  3. accept manual overrides: config `locks.ineligible` ({week: [names]}), and email replies
     "ineligible kyrie" (stored in state/locks.json under "ineligible").
Result: snap.ineligible = {pid: set(game_ids) or {"*"}} for the current week.
"""
from __future__ import annotations

from datetime import datetime

from data import locks as lk


def observe(snap, cfg, state):
    """Record our starting lineup at snap.now, but ONLY when it came from this run's live matchup copies and they
    all agree on it (SleeperClient.matchup_meta[week]["observable"]). A cached, stable or still-flapping copy can
    be hours old: stamping it with snap.now could record "benched after tip" for a player moved in before tip
    and drop his counting score for good. Skipping a look only loses evidence; a wrong one is permanent."""
    rid = cfg["roster_id"]
    m = snap.matchup(rid)
    if not m:
        return
    meta = (getattr(snap, "matchup_meta", None) or {}).get(int(snap.week))
    if not meta or not meta.get("observable"):
        if meta:   # no provenance at all (offline run from cached files) is expected and stays quiet
            snap.failures.append(f"lineup not recorded this run: our matchup entry is not a fresh live copy ({meta.get('how')}, "
                                 f"{meta.get('live', 0)} live copies)")
        return
    obs = state.setdefault("lineup_obs", {}).setdefault(str(snap.week), [])
    starters = [str(p) for p in m.get("starters") or [] if p not in (None, "0")]
    if not obs or obs[-1]["starters"] != starters:
        obs.append({"t": snap.now.isoformat(), "starters": starters})
    else:
        obs[-1]["seen"] = snap.now.isoformat()     # same lineup still in place at this run (needed at tip time)
    for w in list(state["lineup_obs"]):
        if int(w) < snap.week - 1:
            del state["lineup_obs"][w]


def expand(raw) -> list:
    """Stored observations -> sorted [(time, starters)]. An entry is recorded when the lineup changes and its
    "seen" time is the last run that still saw it unchanged, so it yields two points: first and last seen."""
    out = []
    for o in raw:
        s = set(map(str, o["starters"]))
        out.append((datetime.fromisoformat(o["t"]), s))
        if o.get("seen"):
            out.append((datetime.fromisoformat(o["seen"]), s))
    return sorted(out, key=lambda x: x[0])


def spans(raw) -> list:
    """[(first_seen, last_seen, starters)]: each run between first and last saw this same lineup (a change in
    between would have started a new entry), so a tip inside a span tells where he sat at tip."""
    return [(datetime.fromisoformat(o["t"]), datetime.fromisoformat(o.get("seen") or o["t"]), set(map(str, o["starters"])))
            for o in raw]


def from_observations(snap, cfg, state) -> dict:
    rid = cfg["roster_id"]
    seed = ((cfg.get("locks") or {}).get("lineup_seed") or {}).get(snap.week, []) or []
    obs = [(datetime.fromisoformat(o["t"]), set(map(str, o["starters"])))
           for o in list(seed) + state.get("lineup_obs", {}).get(str(snap.week), [])]
    out = {}
    for pid in map(str, snap.roster(rid)["players"]):
        team = snap.players.get(pid, {}).get("team")
        for g in snap.week_games(team) if team else []:
            if not g.started or g.tip is None:
                continue
            after = [s for t, s in obs if t >= g.tip]
            if any(pid not in s for s in after):
                out.setdefault(pid, set()).add(str(g.game_id))
    return out


def manual(snap, cfg, store) -> dict:
    rid = cfg["roster_id"]
    roster = [str(p) for p in snap.roster(rid)["players"]]
    nick, cutoff = cfg.get("locks", {}).get("nicknames", {}), cfg.get("locks", {}).get("fuzzy_cutoff", 0.8)
    out = {}
    for name in (cfg.get("locks", {}).get("ineligible") or {}).get(snap.week, []) or []:
        pid, status, _ = lk.match_name(str(name), roster, snap.players, nick, cutoff)
        if status == "ok":
            out.setdefault(pid, set()).add("*")
    for pid, gids in ((store.get("ineligible") or {}).get(str(snap.week)) or {}).items():
        out.setdefault(pid, set()).update(gids)
    return out


def apply(snap, cfg, state, store):
    """Combine observed + manual ineligibility onto the snapshot. Returns notes for Assumptions."""
    seed = ((cfg.get("locks") or {}).get("lineup_seed") or {}).get(snap.week, []) or []
    raw = list(seed) + state.get("lineup_obs", {}).get(str(snap.week), [])
    snap.lineup_obs = expand(raw)
    snap.lineup_spans = spans(raw)
    obs = from_observations(snap, cfg, state)
    man = manual(snap, cfg, store)
    merged = {}
    for d in (obs, man):
        for pid, g in d.items():
            merged.setdefault(pid, set()).update(g)
    snap.ineligible = merged
    starters = {str(p) for p in (snap.matchup(cfg["roster_id"]) or {}).get("starters") or []}
    return [not_lockable_note(snap, p, merged[p], p in man) for p in merged if p in starters]


def not_lockable_note(snap, pid, gids, manual_: bool) -> str:
    """Name WHICH game can't be locked: an earlier game's lost eligibility says nothing about tonight's game
    (Dec 19: "current game not lockable" printed before his tip referred to an earlier game)."""
    why = "manual" if manual_ else "seen benched after tip"
    if "*" in gids:
        return f"{snap.pname(pid)}: no game this week can be locked ({why})"
    team = snap.players.get(pid, {}).get("team")
    dates = sorted(g.date for g in (snap.week_games(team) if team else []) if str(g.game_id) in gids)
    which = ", ".join(d[5:] for d in dates) if dates else "an earlier game"
    return f"{snap.pname(pid)}: {which} game not lockable ({why})"
