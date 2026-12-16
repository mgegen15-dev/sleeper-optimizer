"""F2: Sleeper's matchup feed counts a score for a starter (starters_points > 0) but our stat-line log has no
game with exactly that FP (stat line missing/late, stat correction, feeds out of step by 0.5). infer_slots then
leaves x=None: the engine believes the slot holds nothing, so the planner seats someone else there for free."""
from model.distributions import ModelBook
from optimize.lock import infer_slots
from optimize.montecarlo import Draws, solve_team
from tests.test_locks import CFG, make_snap


def _state(snap):
    return {x.pid: x for x in infer_slots(snap, 10)}["2090"]


def test_score_kept_when_stat_line_is_missing():
    snap = make_snap(); snap.my_rid = 10
    snap.logs["2090"] = [g for g in snap.logs["2090"] if g.date != "2026-11-25"]
    s = _state(snap)
    assert s.x == 50.0 and s.open_decision


def test_score_kept_when_feeds_disagree_by_half_a_point():
    snap = make_snap(); snap.my_rid = 10
    snap.logs["2090"][-1].fp = 50.5                       # stat correction not yet in the matchup feed
    assert _state(snap).x == 50.0


def test_done_player_score_is_not_given_away():
    # Jerome has no games left and Sleeper counts 50.0 for him: nobody may be planned into his slot for less
    snap = make_snap(); snap.my_rid = 10
    snap.team_games["MEM"] = [g for g in snap.team_games["MEM"] if g.final]
    snap.logs["2090"][-1].fp = 50.5
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    dr = Draws(book, 2000, 3)
    opp = solve_team(snap, 8, book, dr)
    me = solve_team(snap, 10, book, dr, vs=opp.totals)
    sp = me.plan.slots[1]
    assert sp.option == 50.0, f"slot plan ignores the counting score: seq={[(s.pid, s.game.date) for s in sp.seq]}"
