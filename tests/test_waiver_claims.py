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
