"""F3: 'stats pending' (a later game of his team is final but its stat lines aren't posted; also any game the
loader marks final without stats, e.g. ESPN state 'post' for a postponed game). infer_slots sets x but neither
open_decision nor done, so team_inputs/build_plan drop the score and free the slot: someone else is seated."""
from data.loader import Game
from model.distributions import ModelBook
from optimize.montecarlo import build_plan, team_inputs
from tests.test_locks import CFG, make_snap, t


def test_pending_starter_keeps_his_slot_until_stats_post():
    snap = make_snap(now=t("2026-11-27", 22)); snap.my_rid = 10
    for g in snap.team_games["MEM"]:
        g.started = g.final = True                       # 11/27 MEM game final, stat lines not posted yet
    snap.team_games["MEM"].append(Game("MEM9", "2026-11-29", 6, "MEM", "XXX", True, tip=t("2026-11-29", 18)))
    inp = team_inputs(snap, 10)
    s = next(x for x in inp["states"] if x.pid == "2090")
    assert s.pending and s.x == 50.0
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    plan = build_plan(book, inp, {x.index: "hold" for x in inp["states"] if x.open_decision})
    others = [(st.pid, st.game.date) for st in plan.slots[s.index].seq if st.pid != "2090"]
    assert not others, f"pending score given away: slot re-used by {others}"
