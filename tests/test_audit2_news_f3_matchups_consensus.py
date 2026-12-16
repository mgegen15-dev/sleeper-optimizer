"""F3: matchups_consensus lets failed requests vote with the cached copy of an EARLIER run (week_N_try{i}.json),
so old scores can out-vote the fresh ones and overwrite the 'stable' copy."""
import json

import requests

from data import sleeper
from data.sleeper import SleeperClient

OLD = [{"roster_id": 1, "matchup_id": 1, "points": 10.0}, {"roster_id": 2, "matchup_id": 1, "points": 20.0}]
NEW = [{"roster_id": 1, "matchup_id": 1, "points": 55.5}, {"roster_id": 2, "matchup_id": 1, "points": 20.0}]


class Resp:
    status_code = 200

    def __init__(self, d):
        self._d = d

    def json(self):
        return self._d


class Flaky:
    """requests 1-2 succeed with the fresh version, the rest time out"""
    headers = {}

    def __init__(self, ok_tries):
        self.ok = ok_tries

    def get(self, url, timeout=None):
        if "matchups/" in url and any(True for _ in [0]) and self.ok > 0:
            self.ok -= 1
            return Resp(NEW)
        raise requests.ConnectionError()


def test_stale_cached_tries_do_not_outvote_live_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(sleeper.time, "sleep", lambda s: None)
    c = SleeperClient(tmp_path, retries=1)
    (tmp_path / "matchups").mkdir()
    for i in range(5):                                   # left by a run earlier today
        (tmp_path / f"matchups/week_7_try{i}.json").write_text(json.dumps(OLD))
    c.s = Flaky(ok_tries=2)
    data = c.matchups_consensus("L", 7)
    pts = next(m["points"] for m in data if m["roster_id"] == 1)
    assert pts == 55.5, "2 live copies agree; 3 failed requests voted with the old cached file"


def test_all_requests_fail_is_flagged_as_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(sleeper.time, "sleep", lambda s: None)
    c = SleeperClient(tmp_path, retries=1)
    (tmp_path / "matchups").mkdir()
    for i in range(5):
        (tmp_path / f"matchups/week_7_try{i}.json").write_text(json.dumps(OLD))
    c.s = Flaky(ok_tries=0)
    data = c.matchups_consensus("L", 7)
    assert data == OLD and any("cached" in f for f in c.failures)     # still usable, and says so
