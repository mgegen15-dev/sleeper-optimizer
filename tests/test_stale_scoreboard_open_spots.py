"""Two mistakes behind one bad email (Dec 26 2026, anonymised):

1. Every scoreboard copy we were served still showed a starter's PREVIOUS game. The engine took that older, lower
   score as his current one and told the user to bench him. Sleeper's lock map said he wasn't locked and our lineup
   looks had him starting at his latest game's tip, so his latest game was the score.
2. The roster had empty spots, but every pickup was priced as if someone had to be dropped.

All names, ids and teams are synthetic (see test_trust_sleeper_score)."""
import json

from data import eligibility as el
from data.sleeper import SleeperClient
from optimize import scorecheck
from optimize.alternatives import fa_label
from optimize.lock import infer_slots
from optimize.waivers import open_spots
from report.email import combo_line
from tests.test_trust_sleeper_score import BENCHY, OPP, SUB, WALT, WK, g, snap_for, t

GAMES = [g("AAA", "A1", 16, 18), g("AAA", "A2", 18, 18), g("AAA", "A3", 20, 18, False, False)]
OLD, NEW = 27.5, 33.5
STARTING = [(t(17, 12), t(19, 9), {WALT, BENCHY})]            # one unchanged lineup from before to after the tip
BENCHED = [(t(17, 12), t(19, 9), {SUB, BENCHY}), (t(19, 10), t(19, 11), {WALT, BENCHY})]


def stale(spans, copies, locks=None, logs=((16, OLD), (18, NEW))):
    obs = sorted(((x, s) for a, b, s in spans for x in (a, b)), key=lambda o: o[0])
    snap = snap_for(GAMES, list(logs), copies[0], obs, now=t(19, 12))
    snap.lineup_spans = spans
    snap.api_locks = {10: locks or {}, 8: {}}
    snap.matchup_meta = {WK: dict(live=len(copies), how="majority", uncertain=False, observable=True,
                                  slot_values={f"0:{WALT}": list(copies)})}
    return snap


def slot(snap, rid=10, pid=WALT):
    return next(s for s in infer_slots(snap, rid) if s.pid == pid)


def test_every_copy_stale_but_he_started_his_latest_game():
    snap = stale(STARTING, [OLD] * 5)
    s = slot(snap)
    assert s.x == NEW and not s.locked and s.open_decision
    assert scorecheck.cross_check(snap, [s], 10, WK) == []       # the stale copy must not raise a false alarm


def test_stale_majority_loses_to_any_copy_that_knows_the_latest_game():
    snap = stale([], [OLD, NEW, OLD, NEW, OLD])
    s = slot(snap)
    assert s.x == NEW
    assert scorecheck.cross_check(snap, [s], 10, WK) == []


def test_benched_for_the_latest_game_keeps_the_earlier_score():
    assert slot(stale(BENCHED, [OLD] * 5)).x == OLD


def test_no_look_at_the_tip_leaves_the_agreed_score_alone():
    assert slot(stale([], [OLD] * 5)).x == OLD


def test_locked_player_still_scores_his_locked_game():
    s = slot(stale(STARTING, [NEW] * 5, locks={WALT: "A1"}))
    assert s.locked and s.x == OLD


def test_newer_score_without_a_stat_line_is_not_called_stale():
    assert slot(stale(STARTING, [41.0] * 5)).x == 41.0


def test_opponent_gets_the_same_protection():
    snap = stale([], [OLD] * 5)
    snap.my_rid = 8                                              # the player's roster is now the opponent
    assert slot(snap).x == OLD
    snap.opp_looks = {10: (sorted(((x, s) for a, b, s in STARTING for x in (a, b)), key=lambda o: o[0]), STARTING)}
    assert slot(snap).x == NEW


def test_opponent_lineup_is_recorded_only_when_every_copy_agrees(tmp_path):
    snap = stale([], [OLD] * 5)
    client = SleeperClient(str(tmp_path), offline=True)
    client.my_roster_id = 10
    copy = snap.matchups[WK]
    client._note_matchup(WK, copy, [json.dumps(copy)] * 3, "majority")
    snap.matchup_meta = client.matchup_meta
    assert snap.matchup_meta[WK]["slot_values"][f"0:{OPP}"] == [27.0] * 3
    state, cfg = {}, dict(roster_id=10)
    el.observe(snap, cfg, state)
    assert state["opp_obs"][str(WK)]["8"][0]["starters"] == [OPP]
    el.apply(snap, cfg, state, {})
    assert snap.opp_looks[8][0][0][1] == {OPP}

    other = json.loads(json.dumps(copy))
    next(m for m in other if m["roster_id"] == 8)["starters"] = ["0", "0"]
    client._note_matchup(WK, copy, [json.dumps(copy), json.dumps(other)], "majority")
    state = {}
    el.observe(snap, cfg, state)
    assert "opp_obs" not in state


def test_open_spots_ignores_injured_reserve():
    snap = stale([], [OLD] * 5)
    assert open_spots(snap, 10) == 0                             # 3 players, 3 spots
    snap.roster(10)["reserve"] = [SUB]
    assert open_spots(snap, 10) == 1
    snap.roster(10)["players"] = [WALT, BENCHY, SUB, "x1", "x2"]
    assert open_spots(snap, 10) == 0                             # over the limit never goes negative


def test_text_never_names_a_drop_that_is_not_needed():
    assert fa_label(None) == "FA, no drop needed" and fa_label("Bo") == "FA, drop Bo"
    line = combo_line(dict(claim="A", drop=None, bid=3, p_claim=.5, instant="B", drop2="C", exp_dpwin=.01, exp_dplayoff=.01))
    assert "None" not in line and "no drop" in line and "drop C" in line


def test_claim_bids_only_what_it_adds_over_a_free_pickup():
    from optimize.waivers import _price_free_spots
    wc = dict(faab_k=1.0, faab_min_bid=1, faab_max_frac=.5, free_spot_playoff_pp=.3, free_spot_pwin_pp=1.0)

    def row(waivers, dpo):
        return dict(waivers=waivers, dplayoff=dpo, dpwin=0.0, bid=61 if waivers else 0, p_claim=1.0, recommend=True)
    out = [row(True, .028), row(False, .027), row(False, .022), row(True, .060)]
    _price_free_spots(out, 1, wc, 200, 9, lambda b: .8)
    assert out[0]["bid"] <= 3 and not out[0]["recommend"]        # +0.1pp over a $0 pickup is not worth a claim
    assert out[3]["bid"] > 50 and out[3]["recommend"]
    assert out[1]["bid"] == 0 and out[1]["recommend"]
