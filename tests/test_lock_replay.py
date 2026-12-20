"""Replay regression suite for slot score / lock decisions, end to end.

Each scenario replays one run of the optimizer through the real code path that produces a slot's counting score
(x) and lock flag:

    5 Sleeper /matchups copies (+ an optional stable copy from an earlier run)
      -> data.sleeper.SleeperClient.matchups_consensus      (which copy is served, matchup_meta.slot_values)
      -> data.eligibility.observe / apply                    (our lineup snapshots -> lineup_obs, ineligible)
      -> optimize.montecarlo.team_inputs -> optimize.lock.infer_slots / apply_api   (lock map = starters_games)
      -> optimize.scorecheck.cross_check                     (SCORE CHECK FAILED warning or not)

and asserts the slot score, the locked flag and whether a SCORE CHECK warning fires, against the answer Sleeper's
own rules give. Every scenario says in its comment what the right answer is and why.

Sleeper lock-in rules used as the referee:
  * an unlocked starter's slot counts his LATEST game played while in a starting slot (it replaces the earlier
    one, even when lower); a game played on the bench never counts;
  * a locked slot keeps the locked game's score whatever he does later;
  * Sleeper's scoreboard (starters_points) is what decides the matchup: a value every fresh copy agrees on is
    Sleeper's number;
  * our lineup looks are evidence about where he sat, but a look minutes before tip is not proof (the user moves
    players in right before tip).

Scenarios where the current engine gives the wrong answer are xfail(strict=True): when the engine is fixed they
start passing and strict mode makes the suite fail until the mark is removed.

A second check runs over every scenario: the engine may be wrong, but never SILENTLY wrong. If a slot's x differs
from the right answer, the SCORE CHECK backstop has to flag that player.

ALL DATA IS SYNTHETIC: player ids p1..p9, teams T1..T9, invented scores. This repo is public.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import requests

from data import eligibility as el
from data import sleeper
from data.loader import Game, GameLog, Snapshot
from data.sleeper import SleeperClient
from optimize.montecarlo import team_inputs
from optimize.scorecheck import cross_check

TZ = ZoneInfo("America/Chicago")
WK = 9
ME, OPP = 10, 8
LEAGUE_ID = "L0"


def t(day, hh, mm=0):
    return datetime(2026, 12, day, hh, mm, tzinfo=TZ)


# ------------------------------------------------------------------------------------------------ fake Sleeper
class _Resp:
    status_code = 200

    def __init__(self, d):
        self._d = d

    def json(self):
        return copy.deepcopy(self._d)


class _Seq:
    """Serves the given /matchups copies in request order; None = that request fails."""
    headers = {}

    def __init__(self, copies):
        self.copies = list(copies)

    def get(self, url, timeout=None):
        d = self.copies.pop(0)
        if d is None:
            raise requests.ConnectionError()
        return _Resp(d)


# ------------------------------------------------------------------------------------------------ scenario
@dataclass
class Sc:
    id: str
    case: str
    starters: list                 # our starting pids, slot order (all UTIL slots)
    bench: list
    games: dict                    # pid -> [(day, hour, "F" final | "L" live | "S" scheduled)]
    logs: dict                     # pid -> [(day, fp)] this week's stat lines
    copies: list                   # per live request: our starters_points list, or dict(starters=, sp=), or None
    expect: dict                   # pid -> (x, locked)
    warn: set = field(default_factory=set)    # pids the SCORE CHECK must flag
    stable: object = None          # stable copy from an earlier run (same forms as a copy)
    locks: dict | None = field(default_factory=dict)   # starters_games: pid -> day of locked game; None = API down
    obs: list = field(default_factory=list)  # stored lineup looks: (t, [starters]) or (t, [starters], seen_t)
    now: datetime = t(19, 10)
    live_games: bool = False
    pending: set = field(default_factory=set)  # (pid, day) final games whose stat lines are not posted yet
    xfail: str = ""                # current engine gives the wrong x / locked / warning
    silent: str = ""               # ... and the SCORE CHECK backstop does not catch it either


def team_of(pid):
    return "T" + pid[1:]


def gid(pid, day):
    return f"{team_of(pid)}-{day}"


def _entry(sc, c):
    if isinstance(c, dict):
        starters, sp = c["starters"], c["sp"]
    else:
        starters, sp = sc.starters, c
    pts = round(sum(sp), 2)
    return {"roster_id": ME, "matchup_id": 1, "starters": list(starters), "starters_points": list(sp), "points": pts,
            "players": list(sc.starters) + list(sc.bench), "custom_points": None,
            "players_points": {p: v for p, v in zip(starters, sp)}}


def _week(sc, c):
    opp = {"roster_id": OPP, "matchup_id": 1, "starters": ["p90", "p91"], "starters_points": [28.5, 20.0],
           "points": 50.0, "players": ["p90", "p91"], "custom_points": None,
           "players_points": {"p90": 28.5, "p91": 20.0}}
    return [_entry(sc, c), opp]


def build(sc, tmp_path, monkeypatch):
    """Run the scenario through the production code path; returns (snap, states by pid, flagged pids)."""
    monkeypatch.setattr(sleeper.time, "sleep", lambda s: None)
    c = SleeperClient(tmp_path, retries=1)
    c.current_week, c.my_roster_id, c.live_games = WK, ME, sc.live_games
    (tmp_path / "matchups").mkdir(exist_ok=True)
    if sc.stable is not None:
        (tmp_path / f"matchups/week_{WK}_stable.json").write_text(json.dumps(_week(sc, sc.stable)))
    c.s = _Seq([None if x is None else _week(sc, x) for x in sc.copies])
    served = c.matchups_consensus(LEAGUE_ID, WK, tries=len(sc.copies))

    mine = list(sc.starters) + list(sc.bench)
    players = {p: dict(first_name="Rp", last_name=f"Player{p[1:]}", team=team_of(p), fantasy_positions=["SF"],
                       position="SF", injury_status=None) for p in mine + ["p90", "p91"]}
    team_games = {}
    for p in mine + ["p90", "p91"]:
        spec = sc.games.get(p, [(20, 19, "S")])
        team_games[team_of(p)] = [Game(gid(p, d), f"2026-12-{d:02d}", WK, team_of(p), "OPX", True, tip=t(d, hh),
                                       started=s in "FL", final=s == "F") for d, hh, s in spec]
    logs = {}
    for p in mine + ["p90", "p91"]:
        hist = [GameLog(p, f"2026-12-{d:02d}", WK - 1, team_of(p), "OPX", 20.0 + (d % 7)) for d in range(1, 13)]
        logs[p] = hist + [GameLog(p, f"2026-12-{d:02d}", WK, team_of(p), "OPX", fp, gid(p, d))
                          for d, fp in sc.logs.get(p, [])]
    n = len(sc.starters)
    league = dict(roster_positions=["UTIL"] * n + ["BN"] * max(1, len(sc.bench)), scoring_settings={"pts": 1.0},
                  settings={"waiver_clear_days": 2})
    rosters = [dict(roster_id=ME, players=mine, reserve=[], owner_id="u1", settings={}),
               dict(roster_id=OPP, players=["p90", "p91"], reserve=[], owner_id="u2", settings={})]
    snap = Snapshot(sc.now, "2026", WK, league, rosters, [], {WK: served}, players, logs, {}, team_games, [])
    snap.failures = list(c.failures)
    snap.matchup_meta = dict(c.matchup_meta)
    snap.stat_dates = {(team_of(p), f"2026-12-{d:02d}") for p, spec in sc.games.items() for d, _, s in spec
                       if s == "F" and (p, d) not in sc.pending}
    snap.api_locks = None if sc.locks is None else {ME: {p: gid(p, d) for p, d in sc.locks.items()}, OPP: {}}
    snap.my_rid = ME

    cfg = {"roster_id": ME, "locks": {"ineligible": {}}}
    state = {"lineup_obs": {str(WK): [
        dict(t=o[0].isoformat(), starters=list(o[1]), **({"seen": o[2].isoformat()} if len(o) > 2 else {}))
        for o in sc.obs]}}
    el.observe(snap, cfg, state)                     # main.py order: observe, then apply
    el.apply(snap, cfg, state, {})

    states = {s.pid: s for s in team_inputs(snap, ME)["states"] if s.pid}
    flagged = {m["pid"] for m in cross_check(snap, list(states.values()), ME, WK)}
    return snap, states, flagged


# ------------------------------------------------------------------------------------------------ the table
# Recurring shapes: two-slot lineup (p1 target, p2 filler that played Dec 17 for 20.0), p3 on the bench.
FILLER = {"p2": [(17, 18, "F"), (20, 19, "S")], "p3": [(20, 19, "S")]}
FILLER_LOG = {"p2": [(17, 20.0)]}

# Flapping four-slot week (shape of the Dec 19-20 incident, invented numbers):
#   p1 locked to his Dec 14 game (41.5); later games 21.0, 27.5, 27.5 (two later games share the same FP).
#   p2 locked to his Dec 16 game (62.0); Dec 14 was 44.5, no stat line Dec 18 (did not play).
#   p3 unlocked, counting his latest game Dec 19 (24.0); Dec 17 was 16.0.
#   p4 locked to Dec 18 (33.5); Dec 14 was 46.0.
FLAP_GAMES = {"p1": [(14, 18, "F"), (16, 18, "F"), (18, 18, "F"), (19, 18, "F")],
              "p2": [(14, 19, "F"), (16, 19, "F"), (18, 19, "F"), (20, 19, "S")],
              "p3": [(15, 18, "F"), (17, 18, "F"), (19, 19, "F")],
              "p4": [(14, 18, "F"), (16, 18, "F"), (18, 20, "F"), (20, 18, "S")],
              "p5": [(20, 19, "S")]}
FLAP_LOGS = {"p1": [(14, 41.5), (16, 21.0), (18, 27.5), (19, 27.5)],
             "p2": [(14, 44.5), (16, 62.0)],
             "p3": [(15, 9.5), (17, 16.0), (19, 24.0)],
             "p4": [(14, 46.0), (16, 29.5), (18, 33.5)]}
FLAP_OBS = [(t(14, 12), ["p1", "p2", "p3", "p4"], t(20, 9))]     # same lineup seen all week (spans every tip)
FLAP_STARTERS = ["p1", "p2", "p3", "p4"]
FLAP_LOCKS = {"p1": 14, "p2": 16, "p4": 18}
# the five live copies flap on p1 (41.5 / 27.5) and p2 (62.0 / 0.0): no copy and no team entry has a majority, and an
# old version comes back after being replaced, so request order is unreliable
FLAP_COPIES = [[41.5, 0.0, 24.0, 33.5], [27.5, 62.0, 24.0, 33.5], [41.5, 0.0, 24.0, 33.5],
               [27.5, 62.0, 24.0, 33.5], [41.5, 62.0, 24.0, 33.5]]
FLAP_STABLE = [27.5, 0.0, 24.0, 33.5]            # the last majority copy, from an earlier run
FLAP_EXPECT = {"p1": (41.5, True), "p2": (62.0, True), "p3": (24.0, False), "p4": (33.5, True)}

STALE_P3 = [27.5, 62.0, 16.0, 33.5]              # stable copy saved before p3's Dec 19 game was credited
# p1/p2 flap so our entry has no majority (A, B, C, A, D: best 2/5, an old version comes back); p3 is 24.0 in EVERY
# live copy
UNANIMOUS_P3 = [[41.5, 62.0, 24.0, 33.5], [27.5, 62.0, 24.0, 33.5], [27.5, 0.0, 24.0, 33.5],
                [41.5, 62.0, 24.0, 33.5], [41.5, 0.0, 24.0, 33.5]]

# C: p1 played (and was locked to) only his Dec 14 game; his team's later games are final without a stat line for him
C_GAMES = {"p1": [(14, 18, "F"), (16, 18, "F"), (17, 18, "F"), (19, 18, "F")], **FILLER}
C_LOGS = {"p1": [(14, 31.0)], **FILLER_LOG}


SCENARIOS = [
    # ========================================================= A: late move-in before tip (Dec 18-19 incidents)
    # A1. Our last look (17:54) had p1 benched; the user moved him in before the 18:00 tip. He scored 33.5 and every
    # copy credits 33.5 in his slot; the next look (21:39) has him starting. RIGHT: x=33.5, unlocked (he has a game
    # left; nobody locked), no warning. A pre-tip bench look never deletes a score Sleeper credits.
    Sc("A1_move_in_after_last_pretip_look", "A", ["p1", "p2"], ["p3"],
       {"p1": [(18, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(18, 33.5)], **FILLER_LOG},
       copies=[[33.5, 20.0]] * 5, expect={"p1": (33.5, False), "p2": (20.0, False)},
       obs=[(t(18, 17, 54), ["p3", "p2"]), (t(18, 21, 39), ["p1", "p2"], t(19, 9))]),

    # A2. Same move-in, but every run since tip got flapping copies (Sleeper still served the pre-move lineup in 2 of
    # 5), so no after-tip look was ever recorded: the ONLY look is the pre-tip bench one. 3/5 copies (the majority)
    # show the post-move lineup crediting 33.5. RIGHT: x=33.5, unlocked, no warning.
    Sc("A2_move_in_no_look_after_tip", "A", ["p1", "p2"], ["p3"],
       {"p1": [(18, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(18, 33.5)], **FILLER_LOG},
       copies=[[33.5, 20.0], dict(starters=["p3", "p2"], sp=[0.0, 20.0]), [33.5, 20.0],
               dict(starters=["p3", "p2"], sp=[0.0, 20.0]), [33.5, 20.0]],
       expect={"p1": (33.5, False), "p2": (20.0, False)},
       obs=[(t(18, 17, 54), ["p3", "p2"])], now=t(18, 22)),

    # A3. p1 counted 28.5 (Dec 16, started). Dec 18: pre-tip look benched, moved in before tip, scored 18.5. An
    # unlocked slot's score is replaced by his latest game as a starter, even when lower: Sleeper credits 18.5.
    # RIGHT: x=18.5, unlocked, no warning.
    Sc("A3_move_in_later_game_replaces_earlier", "A", ["p1", "p2"], ["p3"],
       {"p1": [(16, 18, "F"), (18, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(16, 28.5), (18, 18.5)], **FILLER_LOG},
       copies=[[18.5, 20.0]] * 5, expect={"p1": (18.5, False), "p2": (20.0, False)},
       obs=[(t(16, 17, 40), ["p1", "p2"]), (t(18, 17, 54), ["p3", "p2"]), (t(18, 21, 39), ["p1", "p2"], t(19, 9))]),

    # A4. Moved in before tip (pre-tip look benched), scored 39.5, and the user locked it: Sleeper's lock map
    # (starters_games) has p1 -> Dec 18 game; every copy credits 39.5. RIGHT: x=39.5, locked, no warning.
    Sc("A4_move_in_then_locked", "A", ["p1", "p2"], ["p3"],
       {"p1": [(18, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(18, 39.5)], **FILLER_LOG},
       copies=[[39.5, 20.0]] * 5, locks={"p1": 18}, expect={"p1": (39.5, True), "p2": (20.0, False)},
       obs=[(t(18, 17, 54), ["p3", "p2"]), (t(18, 21, 39), ["p1", "p2"], t(19, 9))]),

    # A5. Moved in before the Dec 18 tip and locked 39.5; Dec 19 game final (12.0, doesn't count: locked). The private
    # lock API is down, so the lock has to be inferred: Sleeper still credits 39.5 after a later final game he
    # started, which only a lock explains. RIGHT: x=39.5, locked, no warning.
    Sc("A5_move_in_locked_lock_api_down", "A", ["p1", "p2"], ["p3"],
       {"p1": [(18, 18, "F"), (19, 19, "F"), (20, 18, "S")], **FILLER}, {"p1": [(18, 39.5), (19, 12.0)], **FILLER_LOG},
       copies=[[39.5, 20.0]] * 5, locks=None, expect={"p1": (39.5, True), "p2": (20.0, False)},
       obs=[(t(18, 17, 54), ["p3", "p2"]), (t(18, 21, 39), ["p1", "p2"], t(20, 9))], now=t(20, 10)),

    # A6. The converse: p1 counted 28.5 (Dec 16); for Dec 18 he really sat (a recorded lineup spans the tip without
    # him) and scored 18.5 on the bench, which never counts. Sleeper credits 28.5, lock map: not locked.
    # RIGHT: x=28.5, unlocked (and no longer lockable), no warning.
    Sc("A6_real_bench_game_keeps_earlier_score", "A", ["p1", "p2"], ["p3"],
       {"p1": [(16, 18, "F"), (18, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(16, 28.5), (18, 18.5)], **FILLER_LOG},
       copies=[[28.5, 20.0]] * 5, expect={"p1": (28.5, False), "p2": (20.0, False)},
       obs=[(t(16, 17, 40), ["p1", "p2"], t(16, 21)), (t(18, 17, 30), ["p3", "p2"], t(18, 21)),
            (t(19, 9), ["p1", "p2"])]),

    # ===================================================================== B: copies disagree on a slot
    # B1. Dec 19-20 shape: copies flap 41.5/27.5 (p1) and 62.0/0.0 (p2), no majority, the stable copy is served
    # (27.5 and 0.0). The lock map says p1 locked Dec 14 (41.5), p2 locked Dec 16 (62.0). A locked game's stat
    # line is fixed and the right value is among the copies. RIGHT: p1 41.5 locked, p2 62.0 locked, p3 24.0
    # unlocked, p4 33.5 locked; no warning (no slot is unanimous against the engine and the served copy is not a
    # fair referee).
    Sc("B1_flapping_locked_slots_lock_map", "B", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=FLAP_COPIES, stable=FLAP_STABLE, locks=FLAP_LOCKS, expect=FLAP_EXPECT, obs=FLAP_OBS, now=t(20, 10)),

    # B2. Same flapping week, private lock API down. Sleeper's rules still decide it: p1 is credited 41.5 (his Dec 14
    # game) in 3/5 copies although three later games are final and he started them all - only a lock explains
    # that; same for p2's 62.0. RIGHT: p1 41.5 locked, p2 62.0 locked, p3 24.0 unlocked (p4 not asserted).
    Sc("B2_flapping_locked_slots_lock_api_down", "B", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=FLAP_COPIES, stable=FLAP_STABLE, locks=None, obs=FLAP_OBS, now=t(20, 10),
       expect={p: FLAP_EXPECT[p] for p in ("p1", "p2", "p3")},   # p4's Dec 18 lock leaves no trace without the map
       xfail="no lock map + no majority: the engine reads the stale stable copy (p1 27.5 -> matched to a later game, "
             "unlocked; p2 0.0 -> no score) instead of the 41.5/62.0 locks the live copies show",
       silent="served copy is 'last stable' (uncertain) and p1/p2 are not unanimous, so the cross-check skips them"),

    # B3. Live window, no stable copy, five DIFFERENT copies in a forward-only order: the 'newest live' pick serves the
    # last one, which is bogus for the locked slots (p1 27.5, p2 0.0). The lock map pins p1 to Dec 14 (41.5) and
    # p2 to Dec 16 (62.0). RIGHT: p1 41.5 locked, p2 62.0 locked; no warning.
    Sc("B3_newest_copy_bogus_locked_slots", "B", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=[[41.5, 62.0, 24.0, 33.5], [27.5, 62.0, 24.0, 33.5], [41.5, 0.0, 24.0, 33.5],
               [27.5, 0.0, 24.0, 33.5], [27.5, 0.0, 24.0, 33.5]],
       locks=FLAP_LOCKS, expect=FLAP_EXPECT, obs=FLAP_OBS, now=t(20, 10), live_games=True),

    # B4. Copies disagree on an UNLOCKED slot: p3 is 24.0 (his Dec 19 game) in 3/5 copies and 16.0 (Dec 17) in 2/5;
    # p1 also flaps, so no entry majority and the stable copy (p3 16.0, saved before Dec 19 was credited) is served.
    # The lock map says p3 is not locked and our looks show him starting at the Dec 19 tip, so his latest game
    # replaced Dec 17. RIGHT: p3 24.0 unlocked; p1 41.5 locked.
    Sc("B4_flapping_unlocked_slot_stale_stable", "B", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=[[41.5, 62.0, 24.0, 33.5], [27.5, 62.0, 16.0, 33.5], [27.5, 62.0, 24.0, 33.5],
               [41.5, 62.0, 16.0, 33.5], [41.5, 62.0, 24.0, 33.5]],
       stable=STALE_P3, locks=FLAP_LOCKS, expect=FLAP_EXPECT, obs=FLAP_OBS, now=t(20, 10),
       xfail="engine takes p3's 16.0 from the stale stable copy; the lock map then only unlocks it, so x stays 16.0 "
             "instead of his latest game (24.0)",
       silent="p3 is not unanimous across copies and the served copy is uncertain, so the cross-check skips it"),

    # ========================================================= C: lock mapped to an early game, copies say 0
    # C1. Lock map pins p1 to his Dec 14 game (stat line 31.0), later team games final without him (no stat lines),
    # and ALL five copies credit 0.0 in his slot. Dec 20 forensics: the public scoreboard feed can ignore a lock and
    # show the latest (missed) game; the lock map is right. RIGHT: x=31.0 (the locked game), locked, no warning.
    Sc("C1_lock_early_game_all_copies_zero", "C", ["p1", "p2"], ["p3"],
       C_GAMES, C_LOGS,
       copies=[[0.0, 20.0]] * 5, locks={"p1": 14}, expect={"p1": (31.0, True), "p2": (20.0, False)},
       obs=[(t(14, 12), ["p1", "p2"], t(20, 9))], now=t(20, 10)),

    # C2. C1 inside the flapping week: p1/p2 flap, the stale stable copy is served (uncertain), and p4 is pinned by
    # the lock map to his Dec 14 game (46.0) while every live copy (and the stable one) credits 0.0 in his slot.
    # RIGHT: p4 x=46.0 locked (the lock map wins over the feed); the other slots as in B1; no warning.
    Sc("C2_lock_early_game_all_copies_zero_while_flapping", "C", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=[c[:3] + [0.0] for c in FLAP_COPIES], stable=FLAP_STABLE[:3] + [0.0],
       locks={**FLAP_LOCKS, "p4": 14}, expect={**FLAP_EXPECT, "p4": (46.0, True)}, obs=FLAP_OBS, now=t(20, 10)),

    # C3. As C1 with one of the five requests failing: 4 live copies, all crediting 0.0. Still unanimous (>= 3 fresh
    # copies). RIGHT: x=31.0 (the locked game), locked, no warning.
    Sc("C3_lock_early_game_zero_one_request_failed", "C", ["p1", "p2"], ["p3"],
       C_GAMES, C_LOGS,
       copies=[[0.0, 20.0], None, [0.0, 20.0], [0.0, 20.0], [0.0, 20.0]], locks={"p1": 14},
       expect={"p1": (31.0, True), "p2": (20.0, False)}, obs=[(t(14, 12), ["p1", "p2"], t(20, 9))], now=t(20, 10)),

    # ===================================================================== D: copies unanimous, served copy stale
    # D1. p3 is 24.0 in EVERY live copy; p1 flaps, so the stale stable copy (p3 16.0) is served. Lock map: p3 not
    # locked. RIGHT: p3 x=24.0 unlocked and NO warning (Sleeper's number is known; nothing is wrong to warn about).
    Sc("D1_unanimous_unlocked_slot_stale_served", "D", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=UNANIMOUS_P3, stable=STALE_P3, locks=FLAP_LOCKS,
       expect=FLAP_EXPECT, obs=FLAP_OBS, now=t(20, 10),
       xfail="infer_slots reads the served (stale stable) copy's 16.0 for p3; the unanimous 24.0 is only used for "
             "locked slots, so x=16.0 and the SCORE CHECK fires (caught, but the engine plans on a wrong number)"),

    # D2. Same with the lock API down: the stale 16.0 matches p3's Dec 17 game and a later game is final, so a lock
    # gets inferred. Every copy says 24.0, which is his later Dec 19 game: he was not locked. RIGHT: p3 24.0,
    # unlocked, no warning.
    Sc("D2_unanimous_unlocked_slot_stale_served_lock_api_down", "D", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=UNANIMOUS_P3, stable=STALE_P3, locks=None,
       expect={"p3": (24.0, False)}, obs=FLAP_OBS, now=t(20, 10),
       xfail="engine infers a lock of p3's Dec 17 game (16.0) from the stale stable copy; every live copy credits "
             "24.0 (Dec 19), which proves no lock. SCORE CHECK fires"),

    # D3. Locked slot with a stale served copy: p4 locked Dec 18 (33.5); the stable copy still shows 46.0 (Dec 14),
    # every live copy 33.5. RIGHT: p4 33.5 locked, no warning.
    Sc("D3_unanimous_locked_slot_stale_served", "D", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=FLAP_COPIES, stable=[27.5, 0.0, 24.0, 46.0], locks=FLAP_LOCKS, expect=FLAP_EXPECT, obs=FLAP_OBS,
       now=t(20, 10)),

    # D4. Baseline: five identical fresh copies (majority served). RIGHT: every slot as credited, no warning.
    Sc("D4_all_copies_agree", "D", FLAP_STARTERS, ["p5"], FLAP_GAMES, FLAP_LOGS,
       copies=[[41.5, 62.0, 24.0, 33.5]] * 5, stable=FLAP_STABLE, locks=FLAP_LOCKS, expect=FLAP_EXPECT,
       obs=FLAP_OBS, now=t(20, 10)),

    # D5. Unanimous credit the engine cannot tie to a stat line (line not posted yet): p1's Dec 19 game is final but
    # its stats are pending; every copy credits 26.5. RIGHT: x=26.5 (Sleeper's number), unlocked, no warning.
    Sc("D5_unanimous_credit_stat_line_pending", "D", ["p1", "p2"], ["p3"],
       {"p1": [(16, 18, "F"), (19, 18, "F"), (20, 18, "S")], **FILLER}, {"p1": [(16, 28.5)], **FILLER_LOG},
       copies=[[26.5, 20.0]] * 5, pending={("p1", 19)}, expect={"p1": (26.5, False), "p2": (20.0, False)},
       obs=[(t(16, 12), ["p1", "p2"], t(20, 9))], now=t(20, 10)),
]


def _marks(sc, kind):
    reason = sc.xfail if kind == "exact" else sc.silent
    return [pytest.mark.xfail(strict=True, reason=f"[{sc.case}] {reason}")] if reason else []


@pytest.mark.parametrize("sc", [pytest.param(s, id=s.id, marks=_marks(s, "exact")) for s in SCENARIOS])
def test_replay_slot_score_lock_and_warning(sc, tmp_path, monkeypatch):
    _, states, flagged = build(sc, tmp_path, monkeypatch)
    got = {p: (states[p].x, states[p].locked) for p in sc.expect}
    want = {p: (float(x), lk) for p, (x, lk) in sc.expect.items()}
    assert got == want, {p: states[p].note for p in sc.expect}
    assert flagged == sc.warn


@pytest.mark.parametrize("sc", [pytest.param(s, id=s.id, marks=_marks(s, "silent")) for s in SCENARIOS])
def test_replay_never_silently_wrong(sc, tmp_path, monkeypatch):
    """Whatever the engine gets wrong, the SCORE CHECK backstop must flag that player before an email goes out."""
    _, states, flagged = build(sc, tmp_path, monkeypatch)
    wrong = {p for p, (x, _) in sc.expect.items()
             if states[p].x is None or abs(states[p].x - x) > 0.05}
    assert wrong <= flagged, f"wrong and not flagged: {sorted(wrong - flagged)}"


# ===================================================================== E: a ruled-out bench player is never an option
# p3 (bench) is by far the best scorer on the roster and plays tonight, but is listed Out (0% to play). p1 (12.0,
# unlocked) and p2 (20.0) start; p4 (bench) also plays tonight. RIGHT: p3 is not put in the lineup, is not the best
# alternative, is in no move card or DON'T swap, and his bench row says he is ruled out. Control: healthy, he IS the
# move (so the scenario really tests the Out status, not a player the planner would never pick anyway).
E_SC = Sc("E_ruled_out_bench_star", "E", ["p1", "p2"], ["p3", "p4"],
          {"p1": [(18, 18, "F"), (20, 18, "S")], "p2": [(17, 18, "F"), (20, 19, "S")],
           "p3": [(20, 19, "S")], "p4": [(20, 19, "S")]},
          {"p1": [(18, 12.0)], "p2": [(17, 20.0)]}, copies=[[12.0, 20.0]] * 5,
          expect={"p1": (12.0, False), "p2": (20.0, False)},
          obs=[(t(18, 12), ["p1", "p2"], t(20, 9))], now=t(20, 10))


def _analyse_e(tmp_path, monkeypatch, out: bool):
    import os

    import yaml

    import main as M
    from data import news as nw
    monkeypatch.setattr(nw, "apply", lambda *a, **k: [])          # no network
    snap, states, flagged = build(E_SC, tmp_path, monkeypatch)
    assert {p: (states[p].x, states[p].locked) for p in E_SC.expect} == E_SC.expect and not flagged
    snap.logs["p3"] = [GameLog(g.pid, g.date, g.week, g.team, g.opp, g.fp + 24.0, g.game_id) for g in snap.logs["p3"]]
    if out:
        snap.players["p3"]["injury_status"] = "Out"
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(M.__file__), "config.yaml"), encoding="utf-8"))
    cfg["locks"]["ineligible"] = {}
    cfg["sims"]["n_week"] = 2000
    cfg["cache_dir"], cfg["roster_id"] = str(tmp_path), ME
    snap.offline = True
    ctx, _ = M.analyse(snap, cfg, "postgame", {}, {})
    return snap, ctx


def test_replay_E_control_healthy_star_is_moved_in(tmp_path, monkeypatch):
    snap, ctx = _analyse_e(tmp_path, monkeypatch, out=False)
    assert snap.pname("p3") in [r["player"] for r in ctx["lineup"]]


def test_replay_E_ruled_out_bench_player_never_an_option(tmp_path, monkeypatch):
    snap, ctx = _analyse_e(tmp_path, monkeypatch, out=True)
    name = snap.pname("p3")
    assert name not in [r["player"] for r in ctx["lineup"]]
    assert (ctx.get("best_alternative") or {}).get("name") != name
    assert not any(name in d for d in ctx.get("dont") or [])
    assert not any(name in (c.get("text") or "") for c in ctx.get("move_cards") or [])
    row = next(r for r in ctx["players"] if r["name"] == name)
    assert row["pill"] == "BENCH" and "Ruled out" in row["reason"]


@pytest.mark.xfail(strict=True, reason="[E] the ruled-out player is still listed in a move card's 'Also considered' "
                                       "line as a priced option (win % and '+0.0, tie' against the pick)")
def test_replay_E_ruled_out_bench_player_not_in_also_considered(tmp_path, monkeypatch):
    snap, ctx = _analyse_e(tmp_path, monkeypatch, out=True)
    name = snap.pname("p3")
    assert not any(name in (c.get("also_text") or "") for c in ctx.get("move_cards") or [])
