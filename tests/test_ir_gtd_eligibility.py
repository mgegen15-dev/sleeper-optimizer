"""Sleeper's help page lists four basketball tags: GTD, Day-to-Day, Out and IR, and says commissioners can let
Day-to-Day and Out players go on IR. GTD is a separate tag with no setting of its own, so the engine must not treat
reserve_allow_dtd as allowing GTD: it must never recommend moving a GTD player to IR, and a GTD player already on IR
gets a "check Sleeper" card rather than silence or a hard "activate"."""
from optimize import ir
from tests.test_audit2_dec_f5_ir_stash_projected_player import _run as _stash_run
from tests.test_ir import _snap


def _snap_dtd(statuses):
    s = _snap(statuses)
    s.league["settings"]["reserve_allow_dtd"] = 1
    return s


def test_dtd_player_on_ir_stays_quietly_when_league_allows_dtd():
    assert [c for c in ir.ir_actions(_snap_dtd({"a": "DTD"}), 10) if c["kind"] not in ("open_slot", "watch")] == []


def test_gtd_player_on_ir_gets_a_check_card_when_league_allows_dtd():
    cards = [c for c in ir.ir_actions(_snap_dtd({"a": "GTD"}), 10) if c["kind"] != "open_slot"]
    assert len(cards) == 1 and cards[0]["kind"] == "check"
    assert "GTD" in cards[0]["text"] and "Day-to-Day" in cards[0]["also_text"]


def test_gtd_eligibility_is_unknown_not_yes():
    st = ir.allowed_statuses(dict(reserve_allow_dtd=1, reserve_allow_out=1))
    assert st["DTD"] and st["Out"] and st["GTD"] == ir.UNKNOWN
    assert ir.allowed_statuses(dict(reserve_allow_dtd=0))["GTD"] == 0


def test_only_clearly_allowed_tags_can_be_moved_to_ir():
    st = dict(reserve_allow_dtd=1, reserve_allow_out=1)
    assert ir.can_move_to_ir(st, "DTD") and ir.can_move_to_ir(st, "Out") and ir.can_move_to_ir(st, "IR")
    assert not ir.can_move_to_ir(st, "GTD") and not ir.can_move_to_ir(st, None)
    assert not ir.can_move_to_ir(dict(reserve_allow_out=1), "DTD")


def test_gtd_bench_player_is_never_an_ir_stash():
    res = _stash_run({}, status="GTD", allow_dtd=1)
    assert not any(w.get("ir_stash") == "1272" for w in res), "email would say: move a GTD player to IR"
