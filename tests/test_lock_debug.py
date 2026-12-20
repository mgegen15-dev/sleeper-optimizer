"""The encrypted review carries a per-slot lock trace (what Sleeper reports vs what the engine reads)."""
import main as M
from tests.test_locks import make_snap


def test_lock_debug_lists_every_slot_with_sleeper_and_engine_values(tmp_path):
    snap = make_snap()
    snap.my_rid = 10
    d = M.lock_debug(snap, {"roster_id": 10, "cache_dir": str(tmp_path)})
    assert d["week"] == snap.week and len(d["slots"]) == 2
    assert d["served"]["starters_points"] is not None
    assert all("engine_x" in s and "api_game_id" in s for s in d["slots"])
