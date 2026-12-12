"""IR watch: returned or no-longer-eligible IR players must be flagged for activation in the email."""
from types import SimpleNamespace as NS

from optimize import ir


def _snap(statuses, reserve_slots=2):
    players = {pid: dict(first_name="P", last_name=pid, team="AAA", injury_status=st) for pid, st in statuses.items()}
    snap = NS(players=players, league=dict(settings=dict(reserve_slots=reserve_slots, reserve_allow_out=1, reserve_allow_dtd=0)))
    snap.roster = lambda rid: dict(players=list(statuses), reserve=list(statuses))
    snap.week_games = lambda team, week=None: []
    snap.pname = lambda pid: f"P {pid}"
    return snap


def test_out_player_stays_on_ir_quietly():
    assert [c for c in ir.ir_actions(_snap({"a": "Out"}), 10) if c["kind"] != "open_slot"] == []


def test_healthy_player_on_ir_must_be_activated():
    cards = ir.ir_actions(_snap({"a": None}), 10)
    assert cards[0]["kind"] == "activate" and "Activate P a" in cards[0]["text"]


def test_gtd_not_allowed_on_ir_in_this_league_must_be_activated():
    cards = ir.ir_actions(_snap({"a": "GTD"}), 10)
    assert cards[0]["kind"] == "activate"


def test_open_ir_slot_is_reported():
    cards = ir.ir_actions(_snap({"a": "Out"}, reserve_slots=3), 10)
    assert any(c["kind"] == "open_slot" and c["text"].startswith("2 IR slots") for c in cards)
