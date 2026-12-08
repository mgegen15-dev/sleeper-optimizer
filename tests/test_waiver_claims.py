import yaml

from optimize.waivers import claim_probability
from tests.test_locks import make_snap, t

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))


def test_claim_probability_counts_rivals_who_can_outbid():
    snap = make_snap()
    snap.league["settings"]["waiver_budget"] = 200
    snap.rosters[0]["settings"] = {"waiver_budget_used": 0, "waiver_position": 5}
    snap.rosters[1]["settings"] = {"waiver_budget_used": 190, "waiver_position": 1}   # 10 left
    assert claim_probability(snap, CFG, 20) == 1.0          # rival can't outbid 20
    q = CFG["waivers"]["rival_interest"]
    assert abs(claim_probability(snap, CFG, 5) - (1 - q)) < 1e-12        # rival has 10 > 5
    assert abs(claim_probability(snap, CFG, 10) - (1 - q)) < 1e-12       # equal bid, better waiver position wins ties


def test_deadline_alert_fires_once_before_tip():
    import main as M
    snap = make_snap(now=t("2026-11-27", 18, 10))
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg["roster_id"] = 10
    state = {"pregame_sent": ["2026-11-27"], "deadlines": [{"kind": "pickup", "at": t("2026-11-27", 19).isoformat()}]}
    snap.reported_locks = {}
    mode, _, label = M.decide_auto(snap, cfg, state)
    assert mode == "pregame" and label == "pickup-deadline"
    mode2, _, label2 = M.decide_auto(snap, cfg, state)
    assert label2 != "pickup-deadline"                        # once only


def test_rival_interest_calibrated_from_claims():
    from optimize.waivers import calibrate_rival_interest
    tx = [{"type": "waiver", "status": "complete", "adds": {"a": 1}, "leg": 1},
          {"type": "waiver", "status": "failed", "adds": {"a": 2}, "leg": 1},     # contested
          {"type": "waiver", "status": "complete", "adds": {"b": 1}, "leg": 2},
          {"type": "waiver", "status": "complete", "adds": {"c": 1}, "leg": 2},
          {"type": "waiver", "status": "complete", "adds": {"d": 1}, "leg": 3}]
    q = calibrate_rival_interest(tx, n_rivals=9, prior=0.15, prior_n=4)
    raw = 1 - (1 - 0.25) ** (1 / 9)
    assert abs(q - (raw * 4 + 0.15 * 4) / 8) < 1e-12
    assert calibrate_rival_interest([], 9) == 0.15


def test_ir_stash_keeps_player_but_removes_his_games():
    from optimize.montecarlo import team_inputs
    snap = make_snap()
    inp = team_inputs(snap, 10, roster_override=["1380", "1272", "2091", "2065", "2090", "9999"], extra_reserve=["2065"])
    assert "2065" not in inp["pool"] and "2065" in inp["roster"]


def test_claim_deadline_uses_exact_clear_time_same_day():
    from datetime import datetime, date
    from zoneinfo import ZoneInfo
    from optimize.waivers import claim_deadline
    at = datetime(2026, 12, 8, 18, 0, tzinfo=ZoneInfo("America/Chicago"))   # clears Tue 6 PM, not "Mon 11:59 PM"
    assert claim_deadline({"clears": at.date(), "clears_at": at}) == "Tue 6:00 PM"
    assert claim_deadline({"clears": date(2026, 12, 9)}) == "Tue 11:59 PM"
    assert claim_deadline({}) is None
