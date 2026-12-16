"""Lock inference fixes from the engine audit: lineup observations are OUR starters only, "can't tell" trusts
Sleeper's counting score, and a later bench game is not evidence of a lock."""
from data.loader import GameLog
from optimize.lock import infer_slots, obs_owner
from tests.test_locks import make_snap, t


def test_opponent_counting_score_kept():
    # opponent (rid 8) counts 48.0 from BOS 11/25 with BOS playing again: open call, not wiped by MY observations
    snap = make_snap()
    s = {x.pid: x for x in infer_slots(snap, 8)}
    assert s["9001"].x == 48.0 and s["9001"].open_decision


def test_opponent_done_player_banked_score_offered():
    from optimize.montecarlo import team_inputs
    snap = make_snap()
    snap.team_games["ATL"] = [g for g in snap.team_games["ATL"] if g.final]
    inp = team_inputs(snap, 8)
    idx = next(s.index for s in inp["states"] if s.pid == "9002")
    assert inp["options"].get(idx) == ("9002", 41.0)


def test_owner_of_observations():
    snap = make_snap()
    assert obs_owner(snap) == 10                         # the roster holding the observed starters
    assert obs_owner(snap, my_rid=8) == 8                # explicit wins
    snap.my_rid = 8
    assert obs_owner(snap) == 8
    del snap.my_rid
    snap.lineup_obs = []
    assert obs_owner(snap) is None                       # unknown: no roster gets observation-based checks


def test_no_observations_trusts_counting_score():
    snap = make_snap()
    snap.team_games["MEM"] = [g for g in snap.team_games["MEM"] if g.final]
    snap.lineup_obs = []
    assert {x.pid: x for x in infer_slots(snap, 10)}["2090"].x == 50.0
    snap.my_rid = 10                                     # roster known, still no record at tip: counted, flagged
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert s.x == 50.0 and "assumed counted" in s.note


def _later_game(snap):
    """MEM's 11/27 game final with Jerome's 30.0 posted, another MEM game 11/29; still counting 50.0 (11/25)."""
    snap.now = t("2026-11-28", 12)
    for g in snap.team_games["MEM"]:
        g.started = g.final = True
    Game = type(snap.team_games["MEM"][0])
    snap.team_games["MEM"].append(Game("MEM9", "2026-11-29", 6, "MEM", "XXX", True, tip=t("2026-11-29", 18)))
    snap.logs["2090"].append(GameLog("2090", "2026-11-27", 6, "MEM", "XXX", 30.0))
    snap.stat_dates |= {("MEM", "2026-11-27")}
    return snap


def test_later_bench_game_is_not_a_lock():
    snap = _later_game(make_snap())
    snap.lineup_obs = [(t("2026-11-22", 12), {"1380", "2090"}),
                       (t("2026-11-27", 18, 45), {"1380"}),             # benched 15 min before the 11/27 tip
                       (t("2026-11-28", 9), {"1380", "2090"})]
    snap.ineligible = {"2090": {"MEM0", "MEM1"}}
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert not s.locked and not s.lockable


def test_later_starter_game_still_infers_lock():
    snap = _later_game(make_snap())                      # starting at every observation: 11/27 counted unless locked
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert s.locked and s.lock_source == "inferred" and s.x == 50.0


def test_sleeper_unlocked_with_observed_later_bench_is_not_lockable():
    snap = _later_game(make_snap())
    snap.lineup_obs = [(t("2026-11-22", 12), {"1380", "2090"}), (t("2026-11-27", 18, 45), {"1380"}),
                       (t("2026-11-28", 9), {"1380", "2090"})]
    snap.api_locks = {10: {}}
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert not s.locked and not s.lockable


def test_sleeper_unlocked_without_bench_evidence_stays_lockable():
    # Sleeper says unlocked although our observations show him starting at the later tip: no positive evidence
    # of a bench game (a lagging matchup feed explains it too), so the lock option is kept
    snap = _later_game(make_snap())
    snap.api_locks = {10: {}}
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert s.open_decision and s.x == 50.0 and s.lockable


def test_opponent_scores_change_my_lock_call():
    # with the opponent's 75.0 counting and 41.0 banked, locking Jerome's 50 no longer wins
    from model.distributions import ModelBook
    from optimize.montecarlo import Draws, p_win, solve_team
    from tests.test_locks import CFG
    snap = make_snap()
    snap.team_games["ATL"] = [g for g in snap.team_games["ATL"] if g.final]
    snap.logs["9001"][-1].fp = 75.0
    snap.matchups[6][1]["starters_points"] = [75.0, 41.0]
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    draws = Draws(book, 20000, 1)
    opp = solve_team(snap, 8, book, draws)
    me = solve_team(snap, 10, book, draws, vs=opp.totals)
    jerome = next(d for d in me.decisions if d.pid == "2090")
    assert p_win(me.totals, opp.totals) < 0.6 and jerome.choice != "lock"
