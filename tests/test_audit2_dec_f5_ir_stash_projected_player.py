"""F5 (Monday's IR incident): optimize/waivers.py evaluate() offers "add FA, move X to IR" for any bench player
whose Sleeper tag is IR-eligible. A player tagged Out whom Sleeper itself still PROJECTS for a game this week
(the tag is stale, or he is due back) is priced as a certain DNP for every later game (injury_play_prob Out = 0,
the Out-but-projected rule of PR #14 only covers tonight), so stashing him looks free and is recommended."""
import copy

from data.loader import GameLog
from model.distributions import ModelBook
from optimize import waivers as wv
from optimize.montecarlo import Draws, solve_team
from tests.test_locks import CFG, PLAYERS, games, make_snap


class FlatSeason:                                   # playoff odds unchanged by any roster: isolates this week
    def run(self, rosters=None, week_totals=None):
        return {10: 0.5, 8: 0.5}, None


def _run(proj, status="Out", allow_dtd=0):
    cfg = copy.deepcopy(CFG)
    cfg["sims"].update(n_week=2000, n_screen=500)
    snap = make_snap(jerome=12.0); snap.my_rid = 10
    snap.players = copy.deepcopy(PLAYERS)
    snap.players["1272"]["injury_status"] = status                    # Davis (bench), WAS plays Sat 11/28
    snap.proj = proj
    snap.league["settings"].update(reserve_slots=1, reserve_allow_out=1, reserve_allow_dtd=allow_dtd, waiver_budget=100)
    snap.players["7777"] = dict(first_name="Free", last_name="Agent", team="PHX", fantasy_positions=["SF"], position="SF")
    snap.team_games["PHX"] = games("PHX", [("2026-11-28", 19, False)])
    snap.logs["7777"] = [GameLog("7777", f"2026-11-{d:02d}", 5, "PHX", "XXX", 45.0) for d in range(10, 22)]
    book = ModelBook(snap.logs, snap.players, snap.proj, cfg)
    book.today = snap.now.date().isoformat()
    dr = Draws(book, 2000, 7)
    opp = solve_team(snap, 8, book, dr)
    me = solve_team(snap, 10, book, dr, vs=opp.totals)
    vals = {p: 1.0 for p in snap.roster(10)["players"]}
    return wv.evaluate(snap, cfg, book, book, me, opp, FlatSeason(), {10: 0.5, 8: 0.5}, set(), vals)


def test_out_player_without_projection_may_be_stashed():
    assert any(w.get("ir_stash") == "1272" for w in _run({}))        # control: a real Out is a fine IR stash


def test_out_player_sleeper_still_projects_this_week_is_not_an_ir_stash():
    res = _run({"1272": {"2026-11-28": 26.0}})                        # listed Out, projected 26 on Saturday
    assert not any(w.get("ir_stash") == "1272" for w in res), "email would say: move Anthony Davis to IR"
