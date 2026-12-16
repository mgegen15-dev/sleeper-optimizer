"""F9: the correction trigger only looks at the status FIELD (Sleeper Out / ESPN Out). ESPN often keeps
'Day-To-Day' while its comment says 'ruled out for tonight' (see tests/fixtures: LaMelo Ball); the engine's own
keyword rule puts him at P(play) 0, but no status-change email fires."""
from datetime import datetime, timezone

import main as M
from data.news import NewsItem
from tests.test_news import CFG
from tests.test_ruled_out import TONIGHT, _setup


def test_ruled_out_in_espn_comment_triggers_correction():
    snap, me, book, wdates = _setup(0.6, status="GTD", planned=True)
    state = {"tonight_recs": {"date": TONIGHT, "pids": ["bg"]}}
    at = snap.now.astimezone(timezone.utc)
    snap.players["bg"]["news_updated"] = int((at.timestamp() - 7200) * 1000)       # Sleeper tag is 2h older
    it = NewsItem("Ben Benchguard", snap.players["bg"]["team"], "Day-To-Day", None, at,
                  "Benchguard (ankle) has been ruled out for tonight's game.", "", None)
    assert M.ruled_out_recs(snap, CFG, state, items={"bg": it}) == [f"bg:{TONIGHT}"]
    ok = NewsItem("Ben Benchguard", snap.players["bg"]["team"], "Day-To-Day", None, at, "Benchguard (ankle) is questionable tonight.", "", None)
    assert M.ruled_out_recs(snap, CFG, state, items={"bg": ok}) == []
