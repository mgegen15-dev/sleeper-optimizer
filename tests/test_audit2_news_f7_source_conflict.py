"""F7: when Sleeper and ESPN disagree about whether a player is out, the older source is dropped silently:
no note reaches the email. Precedence as shipped: newer timestamp wins outright."""
from datetime import datetime
from zoneinfo import ZoneInfo

from data import news
from tests.test_news import CFG, PLAYERS, snap

UTC = ZoneInfo("UTC")


def build(sleeper_status, sleeper_at, espn_status, espn_at, short=""):
    feed = {"injuries": [{"injuries": [{"status": espn_status, "date": espn_at, "shortComment": short, "longComment": "",
                                        "details": {}, "athlete": {"displayName": "Kyrie Irving", "team": {"abbreviation": "DAL"}}}]}]}
    s = snap()                                                 # now = Fri 2026-11-27 13:00 CT = 19:00Z
    ms = int(datetime.fromisoformat(sleeper_at).replace(tzinfo=UTC).timestamp() * 1000) if sleeper_at else None
    s.players = dict(PLAYERS, **{"1054": dict(PLAYERS["1054"], injury_status=sleeper_status, news_updated=ms)})
    return news.build(s, CFG, news.match(news.parse(feed), s.players)).get("1054")


def flagged(adj):
    return adj is not None and any("disagree" in n.lower() and "check" in n.lower() for n in adj.notes)


def test_espn_out_dropped_because_sleeper_blurb_is_newer_is_flagged():
    # ESPN: Out (fractured thumb) 17:00Z. Sleeper: no injury tag, news_updated 18:30Z. Engine: 0.97, no note at all.
    a = build(None, "2026-11-27T18:30", "Out", "2026-11-27T17:00Z", "Irving (thumb) is out.")
    assert flagged(a)
    assert "Sleeper" in a.notes[-1] and "ESPN" in a.notes[-1] and "17:00" in a.notes[-1] and "18:30" in a.notes[-1]


def test_sleeper_out_overridden_by_newer_espn_is_flagged():
    # Sleeper Out 15:00Z, ESPN Day-To-Day 18:00Z "will play tonight": engine plays him at 0.95 without saying Sleeper says Out
    a = build("Out", "2026-11-27T15:00", "Day-To-Day", "2026-11-27T18:00Z", "Irving (thumb) will play tonight.")
    assert a is not None and a.params("2026-11-27", 0.0)[0] == 0.95
    assert flagged(a)


def test_agreeing_sources_are_not_flagged():
    a = build("GTD", "2026-11-27T15:00", "Day-To-Day", "2026-11-27T18:00Z", "Irving (thumb) is questionable for Friday's game.")
    assert a is not None and not flagged(a)
    assert build(None, "2026-11-27T18:30", "Day-To-Day", "2026-11-27T17:00Z") is None      # 0.97 vs 0.6: Sleeper newer, as before
