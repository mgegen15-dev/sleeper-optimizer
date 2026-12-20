"""Audit: (1) a stale matchup copy must never be recorded as a fresh lineup observation, and (2) in a lock-in
league the current week's copy must not be picked by highest total (an unlocked slot's score is replaced by his
LATEST game, which can be lower, so the older copy can have the higher total). Synthetic data only."""
import copy
import json
from datetime import timedelta

import requests
import yaml

from data import eligibility as el
from data import sleeper
from data.sleeper import SleeperClient
from tests.test_locks import make_snap

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
CFG["locks"]["ineligible"] = {}
ME, OPP = 10, 8


def copy_(starters, pts=50.0, opp=40.0, sp=None):
    return [{"roster_id": ME, "matchup_id": 1, "starters": list(starters), "points": pts,
             "starters_points": sp if sp is not None else [pts]},
            {"roster_id": OPP, "matchup_id": 1, "starters": ["9001", "9002"], "points": opp, "starters_points": [opp]}]


class Resp:
    status_code = 200

    def __init__(self, d):
        self._d = d

    def json(self):
        return copy.deepcopy(self._d)


class Seq:
    """Serves the given copies in request order; None = the request fails."""
    headers = {}

    def __init__(self, copies):
        self.copies = list(copies)

    def get(self, url, timeout=None):
        d = self.copies.pop(0)
        if d is None:
            raise requests.ConnectionError()
        return Resp(d)


def client(tmp_path, monkeypatch, copies, week=6, stable=None, cached=None):
    monkeypatch.setattr(sleeper.time, "sleep", lambda s: None)
    c = SleeperClient(tmp_path, retries=1)
    c.current_week, c.my_roster_id = week, ME
    (tmp_path / "matchups").mkdir(exist_ok=True)
    if stable is not None:
        (tmp_path / f"matchups/week_{week}_stable.json").write_text(json.dumps(stable))
    for i, d in enumerate(cached or []):
        (tmp_path / f"matchups/week_{week}_try{i}.json").write_text(json.dumps(d))
    c.s = Seq(copies)
    return c


def snap_from(c, data, week=6):
    snap = make_snap()
    snap.matchups = {week: data}
    snap.matchup_meta = dict(c.matchup_meta)
    snap.failures = c.failures
    return snap


PRE = ["1380"]              # 5:50 copy: player 2090 on the bench
POST = ["1380", "2090"]     # 5:58 move: 2090 starting


# ---------------------------------------------------------------- 1. stale copies are not fresh observations
def test_stale_stable_copy_after_tip_is_not_recorded(tmp_path, monkeypatch):
    """User moves 2090 in at 5:58, he tips at 6:00; at 6:05 the five live copies flap (no majority, starters
    differ) and the consensus serves the 5:50 stable copy with him benched. That must not be saved as
    'benched at 6:05'."""
    flap = [copy_(POST), copy_(PRE, 49), copy_(POST, 51), copy_(PRE, 48), copy_(POST, 52, 41)]
    c = client(tmp_path, monkeypatch, flap, stable=copy_(PRE, 30))
    data = c.matchups_consensus("L", 6)
    assert next(m for m in data if m["roster_id"] == ME)["starters"] == PRE     # the old copy is served...
    snap = snap_from(c, data)
    state = {}
    el.observe(snap, CFG, state)
    assert not state.get("lineup_obs", {}).get("6")                              # ...but not recorded
    assert c.matchup_meta[6]["observable"] is False


def test_all_requests_failed_cached_copies_are_not_recorded(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch, [None] * 5, cached=[copy_(PRE)] * 5)
    data = c.matchups_consensus("L", 6)
    state = {}
    el.observe(snap_from(c, data), CFG, state)
    assert not state.get("lineup_obs", {}).get("6") and c.matchup_meta[6]["live"] == 0


def test_majority_of_pre_move_copies_is_not_recorded(tmp_path, monkeypatch):
    """3 live copies still show the pre-move lineup, 2 show the move: the majority is served for scoring, but
    our own lineup is in flux this run, so it is not evidence of where he sat."""
    c = client(tmp_path, monkeypatch, [copy_(PRE)] * 3 + [copy_(POST)] * 2)
    data = c.matchups_consensus("L", 6)
    state = {}
    el.observe(snap_from(c, data), CFG, state)
    assert not state.get("lineup_obs", {}).get("6")


def test_live_unanimous_lineup_is_recorded(tmp_path, monkeypatch):
    # scores flap (stats posting), our starters agree in every live copy: a fresh observation
    c = client(tmp_path, monkeypatch, [copy_(POST, p) for p in (50, 50, 50, 52, 50)])
    data = c.matchups_consensus("L", 6)
    snap = snap_from(c, data)
    state = {}
    el.observe(snap, CFG, state)
    assert state["lineup_obs"]["6"] == [{"t": snap.now.isoformat(), "starters": POST}]


def test_failed_requests_do_not_count_toward_freshness(tmp_path, monkeypatch):
    # 1 live copy agrees with nothing stale: the 4 failed requests' cached files (pre-move) must not vote
    c = client(tmp_path, monkeypatch, [copy_(POST)] + [None] * 4, cached=[copy_(PRE)] * 5)
    data = c.matchups_consensus("L", 6)
    assert next(m for m in data if m["roster_id"] == ME)["starters"] == POST
    assert c.matchup_meta[6]["live"] == 1 and c.matchup_meta[6]["observable"] is True


def test_observe_without_provenance_is_skipped():
    snap = make_snap()
    snap.matchup_meta = {}                    # e.g. an offline run from cached files
    state = {}
    el.observe(snap, CFG, state)
    assert not state.get("lineup_obs", {}).get("6")
    snap.matchup_meta = {6: {"observable": False, "how": "last stable", "live": 5}}
    el.observe(snap, CFG, state)
    assert not state.get("lineup_obs", {}).get("6")
    assert any("not recorded" in f for f in snap.failures)


def test_stale_observation_does_not_extend_seen():
    """An unchanged lineup's 'seen' time is proof he was still there; a stale copy must not extend it past tip."""
    snap = make_snap()
    state = {}
    el.observe(snap, CFG, state)
    first = copy.deepcopy(state["lineup_obs"]["6"])
    snap.now = snap.now + timedelta(hours=1)
    snap.matchup_meta = {6: {"observable": False, "how": "last stable", "live": 5}}
    el.observe(snap, CFG, state)
    assert state["lineup_obs"]["6"] == first


# ---------------------------------------------------------------- 2. no 'highest total' for the current week
def test_older_copy_with_higher_total_is_not_picked(tmp_path, monkeypatch):
    """Slot A: his 30-pt game was replaced by tonight's 12 (unlocked slot -> latest game counts). The newer
    copy has the LOWER total; request order shows it is the newer one."""
    old, new = copy_(POST, 80, sp=[50, 30]), copy_(POST, 62, sp=[50, 12])
    c = client(tmp_path, monkeypatch, [old, old, new, new, new][:2] + [copy_(POST, 70, sp=[50, 20]), new, new])
    c.matchups_consensus("L", 6)   # 2/5 old, 1 mid, 2 new: no majority; order old -> mid -> new never goes back
    d = json.loads((tmp_path / "matchups/week_6.json").read_text())
    assert next(m for m in d if m["roster_id"] == ME)["points"] == 62
    assert "highest total" not in c.failures[-1] and "newest" in c.failures[-1]


def test_flapping_order_falls_back_to_our_majority_among_fresh(tmp_path, monkeypatch):
    a, b = copy_(POST, 62, opp=40), copy_(POST, 80, opp=41)
    # a, b, a, b, a goes back and forth: request order is not reliable. Opponent differs too -> no full majority
    seq = [a, b, copy_(POST, 62, opp=42), b, copy_(POST, 62, opp=43)]
    c = client(tmp_path, monkeypatch, seq)
    d = c.matchups_consensus("L", 6)
    assert next(m for m in d if m["roster_id"] == ME)["points"] == 62            # 3/5 fresh copies for our team
    assert "our team's majority" in c.failures[-1]


def test_ambiguous_our_entry_returns_stable_and_is_uncertain(tmp_path, monkeypatch):
    a, b, x = copy_(POST, 62), copy_(POST, 80), copy_(POST, 70)
    stable = copy_(POST, 55)
    c = client(tmp_path, monkeypatch, [a, b, a, b, x], stable=stable)
    d = c.matchups_consensus("L", 6)
    assert d == stable
    assert "last stable" in c.failures[-1]
    assert c.matchup_meta[6]["observable"] is False and c.matchup_meta[6]["uncertain"] is True
    state = {}
    el.observe(snap_from(c, d), CFG, state)
    assert not state.get("lineup_obs", {}).get("6")


def test_previous_week_score_only_flap_still_uses_total(tmp_path, monkeypatch):
    # not the week being played: unchanged behaviour
    seq = [copy_(POST, p) for p in (10, 12, 14, 11, 13)]
    c = client(tmp_path, monkeypatch, seq, week=6)
    c.current_week = 7
    d = c.matchups_consensus("L", 6)
    assert next(m for m in d if m["roster_id"] == ME)["points"] == 14


def test_current_week_prefers_last_majority_copy_over_newest_when_copies_all_differ(tmp_path, monkeypatch):
    """Dec 19: 5 versions in 5 requests; 'newest by request order' served a bogus copy. With a stable (last
    majority) copy on file, use it, and don't record a lineup look from it."""
    seq = [copy_(POST, p) for p in (10, 12, 14, 11, 13)]
    stable = copy_(POST, 9)
    c = client(tmp_path, monkeypatch, seq, stable=stable)
    d = c.matchups_consensus("L", 6)
    assert d == stable and c.matchup_meta[6]["uncertain"] is True and c.matchup_meta[6]["observable"] is False


def test_meta_records_each_slot_value_across_live_copies(tmp_path, monkeypatch):
    seq = [copy_(POST, p) for p in (10, 12, 14, 11, 13)]
    c = client(tmp_path, monkeypatch, seq)
    c.matchups_consensus("L", 6)
    sv = c.matchup_meta[6]["slot_values"]
    assert sv and all(len(v) == 5 for v in sv.values())
