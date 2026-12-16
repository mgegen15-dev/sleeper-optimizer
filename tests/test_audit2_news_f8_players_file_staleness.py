"""F8: every Sleeper injury_status comes from players_nba.json, refetched at most once per 24h (data/sleeper.py
players()). A GTD -> Out change at 11:55 AM is invisible to the 5 PM email AND to the status-change check until the
next day's refetch, and nothing in the email says how old the injury tags are."""
import json
import os
import time
from types import SimpleNamespace

import main as M
from data.sleeper import SleeperClient


class Resp:
    status_code = 200

    def json(self):
        return {"p1": {"first_name": "A", "last_name": "B", "team": "DAL", "injury_status": "Out"}}


class Live:
    headers = {}

    def get(self, url, timeout=None):
        return Resp()


def test_three_hour_old_players_file_is_refetched(tmp_path):
    f = tmp_path / "players_nba.json"
    f.write_text(json.dumps({"p1": {"first_name": "A", "last_name": "B", "team": "DAL", "injury_status": "GTD"}}))
    old = time.time() - 3 * 3600
    os.utime(f, (old, old))
    c = SleeperClient(tmp_path, retries=1)
    c.s = Live()
    try:
        players = c.players(max_age_h=2)       # fixed signature (loader passes http.players_max_age_h)
    except TypeError:
        players = c.players()                  # as shipped
    assert players["p1"]["injury_status"] == "Out", "status read from a 3h-old file while Sleeper already says Out"


def test_email_says_how_old_the_injury_tags_are():
    f = getattr(M, "status_age_note", None)
    assert f is not None, "no age-of-injury-tags line exists (only the fixed text 'players <=24h')"
    assert f(SimpleNamespace(players_age_h=0.2)) is None
    note = f(SimpleNamespace(players_age_h=19.5))
    assert "19.5" in note and "check" in note.lower()
