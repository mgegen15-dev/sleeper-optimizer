"""Sleeper's credited starters_points is authoritative: our own lineup looks must never delete a score Sleeper credits.

Incident (anonymised): a look 6 minutes before a 6:00 PM tip had a player on the bench; the email told the user to
move him in and the user did, before tip. He scored 35 and Sleeper credits 35 in his slot. The next look was after
tip (him starting). played_as_starter() trusted the pre-tip look, the engine dropped the 35 ("no counting score on
record") and recommended benching him, which would have thrown the 35 away.

All names, ids and teams below are synthetic."""
from datetime import datetime
from zoneinfo import ZoneInfo

from data.loader import Game, GameLog, Snapshot
from optimize.lock import infer_slots
from optimize.montecarlo import team_inputs

TZ = ZoneInfo("America/Chicago")
WK = 9
WALT, BENCHY, SUB, OPP = "t100", "t101", "t102", "t900"
PLAYERS = {
    WALT: dict(first_name="Jay", last_name="Walt", team="AAA", fantasy_positions=["PG"], position="PG"),
    BENCHY: dict(first_name="Bo", last_name="Benchy", team="BBB", fantasy_positions=["SF"], position="SF"),
    SUB: dict(first_name="Sam", last_name="Sub", team="DDD", fantasy_positions=["C"], position="C"),
    OPP: dict(first_name="Opp", last_name="Onlyone", team="CCC", fantasy_positions=["PF"], position="PF"),
}


def t(d, hh, mm=0):
    return datetime.fromisoformat(f"2026-12-{d:02d}T{hh:02d}:{mm:02d}").replace(tzinfo=TZ)


def g(team, gid, d, hh, started=True, final=True):
    return Game(gid, f"2026-12-{d:02d}", WK, team, "ZZZ", True, tip=t(d, hh), started=started, final=final)


def snap_for(walt_games, walt_logs, sp, obs, now, posted=None):
    """Two UTIL slots: Walt in slot 0 (starters_points sp), Benchy in slot 1 (20.0 from a final game, more to come)."""
    tg = {"AAA": walt_games,
          "BBB": [g("BBB", "B1", 17, 18), g("BBB", "B2", 20, 18, False, False)],
          "DDD": [g("DDD", "D1", 20, 19, False, False)],
          "CCC": [g("CCC", "C1", 17, 18), g("CCC", "C2", 20, 18, False, False)]}
    hist = {pid: [GameLog(pid, f"2026-12-{d:02d}", WK - 1, PLAYERS[pid]["team"], "ZZZ", float(base + (d % 5)))
                  for d in range(1, 13)] for pid, base in [(WALT, 30), (BENCHY, 22), (SUB, 18), (OPP, 25)]}
    hist[WALT] += [GameLog(WALT, f"2026-12-{d:02d}", WK, "AAA", "ZZZ", fp) for d, fp in walt_logs]
    hist[BENCHY] += [GameLog(BENCHY, "2026-12-17", WK, "BBB", "ZZZ", 20.0)]
    hist[OPP] += [GameLog(OPP, "2026-12-17", WK, "CCC", "ZZZ", 27.0)]
    league = dict(roster_positions=["UTIL", "UTIL", "BN"], scoring_settings={"pts": 1.0},
                  settings={"waiver_clear_days": 2})
    rosters = [dict(roster_id=10, players=[WALT, BENCHY, SUB], reserve=[], owner_id="u1", settings={}),
               dict(roster_id=8, players=[OPP], reserve=[], owner_id="u2", settings={})]
    matchups = {WK: [dict(roster_id=10, matchup_id=1, starters=[WALT, BENCHY], starters_points=[sp, 20.0],
                          points=sp + 20.0),
                     dict(roster_id=8, matchup_id=1, starters=[OPP, "0"], starters_points=[27.0, 0.0], points=27.0)]}
    snap = Snapshot(now, "2026", WK, league, rosters, [], matchups, PLAYERS, hist, {}, tg, [])
    snap.stat_dates = {(x.team, x.date) for gs in tg.values() for x in gs if x.final} if posted is None else posted
    snap.lineup_obs = obs
    snap.my_rid = 10
    return snap


def walt(snap):
    return {s.pid: s for s in infer_slots(snap, 10)}[WALT]


def incident(sp=35.0):
    # Walt: 6:00 PM tip tonight (final, 35.0), another game in two days. Look at 5:54 PM: benched (Sub starting).
    # User moved him in ~5:57. Next look 9:39 PM: Walt starting.
    games = [g("AAA", "A1", 18, 18), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(18, 17, 54), {BENCHY, SUB}), (t(18, 21, 39), {WALT, BENCHY})]
    return snap_for(games, [(18, 35.0)], sp, obs, now=t(18, 21, 45))


# ---------------------------------------------------------------- the incident
def test_incident_pre_tip_bench_look_does_not_delete_sleepers_credited_score():
    s = walt(incident())
    assert s.x == 35.0, f"Sleeper credits 35.0 but the engine dropped it: {s.note!r}"
    assert s.open_decision and s.lockable and not s.locked
    assert "trusting Sleeper" in s.note


def test_incident_slot_is_neither_free_nor_forfeited():
    snap = incident()
    inp = team_inputs(snap, 10)
    s = next(x for x in inp["states"] if x.pid == WALT)
    assert s.x == 35.0 and s.lockable                    # a lockable 35 is on record: the slot is not "free"
    # the lock option prices exactly Sleeper's credited score
    from optimize.montecarlo import build_plan
    from model.distributions import ModelBook
    from tests.test_locks import CFG
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    plan = build_plan(book, inp, {s.index: "lock"})
    assert plan.slots[s.index].frozen == 35.0


def test_genuine_bench_game_still_has_no_score():
    # Sleeper credits nothing in his slot (he really sat for that game): no score, and our looks explain why
    s = walt(incident(sp=0.0))
    assert s.x is None and not s.open_decision
    assert "bench" in s.note


# ---------------------------------------------------------------- 2a: equal-FP collision
def test_equal_fp_prefers_the_game_he_started_and_keeps_the_score():
    # 12/16: started, 30.0 (counts). 12/18: benched (before and after tip), also 30.0 (doesn't count).
    # Back in the lineup the next morning. Sleeper credits 30.0: it is the 12/16 game.
    games = [g("AAA", "A0", 16, 18), g("AAA", "A1", 18, 18), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(16, 17, 50), {WALT, BENCHY}), (t(18, 17, 54), {BENCHY, SUB}), (t(18, 21, 39), {BENCHY, SUB}),
           (t(19, 9), {WALT, BENCHY})]
    s = walt(snap_for(games, [(16, 30.0), (18, 30.0)], 30.0, obs, now=t(19, 10)))
    assert s.x == 30.0
    assert "2026-12-16" in s.note and not s.locked


# ---------------------------------------------------------------- 2b: live game must not hide the counting score
def test_live_game_does_not_hide_counting_score_without_stat_line():
    # Sleeper credits 30.0 from 12/16 (stat line missing), tonight's game is live (12.0 so far)
    games = [g("AAA", "A0", 16, 18), g("AAA", "A1", 18, 18, True, False), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(16, 17, 50), {WALT, BENCHY}), (t(18, 18, 30), {WALT, BENCHY})]
    s = walt(snap_for(games, [(18, 12.0)], 30.0, obs, now=t(18, 18, 35)))
    assert s.x == 30.0 and s.in_progress is not None and not s.open_decision


# ---------------------------------------------------------------- 2c: stats pending
def test_stats_pending_score_survives_a_pre_tip_bench_look():
    # 12/16: a look 10 min before tip had him benched, user started him, Sleeper credits 30.0.
    # 12/18 final but stat lines not posted yet.
    games = [g("AAA", "A0", 16, 18), g("AAA", "A1", 18, 18), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(16, 17, 50), {BENCHY, SUB}), (t(16, 21), {WALT, BENCHY}), (t(18, 22), {WALT, BENCHY})]
    posted = {("AAA", "2026-12-16"), ("BBB", "2026-12-17"), ("CCC", "2026-12-17")}
    s = walt(snap_for(games, [(16, 30.0)], 30.0, obs, now=t(18, 22, 30), posted=posted))
    assert s.pending and s.x == 30.0


# ---------------------------------------------------------------- 2d: Sleeper lock map uses Sleeper's number
def test_api_lock_uses_the_locked_games_stat_line():
    """Dec 19: a flapping matchup copy showed two LOCKED slots at wrong values (38 -> 26, 32.5 -> 0); the locked
    game's stat line is fixed, so it wins over the copy's number."""
    games = [g("AAA", "A0", 16, 18), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(16, 17, 50), {WALT, BENCHY}), (t(16, 21), {WALT, BENCHY})]
    snap = snap_for(games, [(16, 30.5)], 30.0, obs, now=t(17, 10))    # stat correction not in Sleeper yet
    snap.api_locks = {10: {WALT: "A0"}, 8: {}}
    s = walt(snap)
    assert s.locked and s.lock_source == "sleeper" and s.x == 30.5


# ---------------------------------------------------------------- 2e: pre-tip bench look can't flip a lock
def _later_game_obs(after_tip_starting):
    # Sleeper credits 30.0 (12/16) although 12/18 is final (22.0): locked to 12/16, or he sat for 12/18.
    games = [g("AAA", "A0", 16, 18), g("AAA", "A1", 18, 18), g("AAA", "A2", 20, 18, False, False)]
    after = {WALT, BENCHY} if after_tip_starting else {BENCHY, SUB}
    obs = [(t(16, 17, 50), {WALT, BENCHY}), (t(18, 17, 54), {BENCHY, SUB}), (t(18, 21, 39), after),
           (t(19, 9), {WALT, BENCHY})]
    return snap_for(games, [(16, 30.0), (18, 22.0)], 30.0, obs, now=t(19, 10))


def test_pre_tip_bench_look_contradicted_after_tip_does_not_unlock():
    s = walt(_later_game_obs(after_tip_starting=True))
    assert s.x == 30.0 and s.locked and s.lock_source == "inferred"


def test_bench_before_and_after_tip_still_means_unlocked_not_lockable():
    s = walt(_later_game_obs(after_tip_starting=False))
    assert s.x == 30.0 and not s.locked and not s.lockable


# ---------------------------------------------------------------- Dec 20: every copy credits a locked slot differently
def _locked_snap(slot_values):
    games = [g("AAA", "A0", 16, 18), g("AAA", "A2", 20, 18, False, False)]
    obs = [(t(16, 17, 50), {WALT, BENCHY}), (t(16, 21), {WALT, BENCHY})]
    snap = snap_for(games, [(16, 30.5)], 0.0, obs, now=t(17, 10))
    snap.api_locks = {10: {WALT: "A0"}, 8: {}}
    snap.matchup_meta = {WK: dict(how="last stable", uncertain=True, slot_values={f"0:{WALT}": slot_values})}
    return snap


def test_locked_slot_keeps_lock_game_even_when_every_copy_shows_latest_game():
    """Dec 20 forensics: the public scoreboard feed can ignore a lock in every copy (showing the latest, missed game
    as 0) while the lock map is right. The lock game's stat line wins; the note says what the feed shows."""
    s = walt(_locked_snap([0.0] * 5))
    assert s.locked and s.x == 30.5 and "ignores the lock" in s.note


def test_locked_slot_keeps_stat_line_when_copies_flap():
    s = walt(_locked_snap([0.0, 30.5, 0.0, 30.5, 30.5]))
    assert s.locked and s.x == 30.5


def test_cross_check_uses_unanimous_copies_even_when_served_copy_is_stale():
    from types import SimpleNamespace as NS
    from optimize import scorecheck as sc
    snap = NS(matchup_meta={9: dict(how="last stable", uncertain=True, slot_values={"0:z1": [0.0, 0.0, 0.0]})},
              players={"z1": {"team": "AAA"}}, week_games=lambda team, w=None: [])
    st = NS(pid="z1", x=32.5, slot="SF", index=0, in_progress=None, next_game=None)
    out = sc.cross_check(snap, [st], 10, 9)
    assert [(m["engine"], m["sleeper"]) for m in out] == [(32.5, 0.0)]
    # the same slot in Sleeper's lock map is scored from the locked game: the feed is no referee for it
    st.lock_source = "sleeper"
    assert sc.cross_check(snap, [st], 10, 9) == []
