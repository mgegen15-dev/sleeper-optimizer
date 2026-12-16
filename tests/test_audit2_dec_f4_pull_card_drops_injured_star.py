"""F4: optimize/alternatives.py why_not_pull() picks the player to DROP for its "Pull X: pick up FA for Y" card by
this week's mu * P(play). An injured star (Out this week -> P(play) 0) therefore sorts as the least valuable
bench player and is named as the drop, ahead of healthy scrubs. alternatives.evaluate() and waivers use
rest-of-season value for the same choice; this path ignores it."""
import copy

from data.loader import Game, GameLog
from model.distributions import ModelBook
from optimize import alternatives as alt
from optimize.montecarlo import Draws, solve_team
from optimize.trades import player_week_value
from tests.test_locks import CFG, PLAYERS, games, make_snap


def test_pull_card_never_drops_the_injured_star_over_a_scrub():
    snap = make_snap(jerome=12.0); snap.my_rid = 10                       # poor counting score: an open ride call
    snap.players = copy.deepcopy(PLAYERS)
    snap.players["1272"]["injury_status"] = "Out"                         # Davis: 50 FP/G, out this week
    snap.players["7777"] = dict(first_name="Free", last_name="Agent", team="PHX", fantasy_positions=["SF"], position="SF")
    snap.team_games["PHX"] = games("PHX", [("2026-11-28", 19, False)])
    snap.logs["7777"] = [GameLog("7777", f"2026-11-{d:02d}", 5, "PHX", "XXX", 45.0) for d in range(10, 22)]
    for team, gl in snap.team_games.items():                              # next week exists (rest-of-season value)
        gl.append(Game(f"{team}w7", "2026-12-01", 7, team, "XXX", True))
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    dr = Draws(book, 2000, 7)
    opp = solve_team(snap, 8, book, dr)
    me = solve_team(snap, 10, book, dr, vs=opp.totals)
    book_ros = ModelBook(snap.logs, snap.players, snap.proj, CFG, ros=True)
    vals = {p: player_week_value(book_ros, snap, p) for p in snap.roster(10)["players"]}
    assert vals["1272"] > vals["2065"]                                    # rest of season Davis >> K. Johnson
    try:
        out = alt.why_not_pull(snap, CFG, book, me, opp.totals, dr, values_ros=vals)
    except TypeError:
        out = alt.why_not_pull(snap, CFG, book, me, opp.totals, dr)
    drops = {w["best_fa"]["drop"] for w in out.values() if w.get("best_fa")}
    assert drops, "fixture should produce a free-agent pull option"
    assert "Anthony Davis" not in drops, f"pull card drops the injured star: {drops}"
