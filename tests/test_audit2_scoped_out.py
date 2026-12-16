"""Dec 16 2026: a starter ruled out for Wednesday only (ESPN return date the next day, Sleeper still projecting
~26 on Thu and Sat) was priced at 0% for every game left, because Sleeper's Out tag has no end date and ESPN's
entry was dropped as the older one. Synthetic data only."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import yaml

from data import news
from data.loader import Game, Snapshot

TZ = ZoneInfo("America/Chicago")
CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
WED, THU, SAT = "2026-12-16", "2026-12-17", "2026-12-19"


def setup(status="Out", sleeper_newer=True, proj=None, ret=THU):
    now = datetime.fromisoformat(f"{WED}T15:00").replace(tzinfo=TZ)
    espn_at = datetime(2026, 12, 16, 17, 36, tzinfo=timezone.utc)
    sl_at = espn_at.timestamp() * 1000 + (3600e3 if sleeper_newer else -3600e3)
    players = {"w": dict(first_name="Pat", last_name="Wing", team="AAA", injury_status=status, news_updated=sl_at)}
    tg = {"AAA": [Game(f"AAA-{d}", d, 8, "AAA", "OPP", True, tip=datetime.fromisoformat(f"{d}T18:30").replace(tzinfo=TZ))
                  for d in (WED, THU, SAT)]}
    for g in tg["AAA"]:
        g.started = False
    snap = Snapshot(now, "2026", 8, dict(roster_positions=["UTIL"], scoring_settings={}, settings={}), [], [], {}, players, {},
                    {"w": proj if proj is not None else {WED: 0.0, THU: 26.3, SAT: 26.5}}, tg, [])
    it = news.NewsItem("Pat Wing", "AAA", "Out", None, espn_at, "Wing (finger) has been ruled out for Wednesday's game.", "", ret)
    return snap, it


def probs(adj):
    return [adj.params(d, 0.0)[0] for d in (WED, THU, SAT)]


def test_out_tonight_only_is_not_out_all_week_when_sleeper_is_newer():
    snap, it = setup(sleeper_newer=True)
    adj = news.build(snap, CFG, {"w": it})["w"]
    rp = CFG["news"]["out_return_p"]
    assert probs(adj) == [0.0, rp, rp]
    assert any("scoped" in n for n in adj.notes)


def test_same_when_espn_is_newer():
    snap, it = setup(sleeper_newer=False)
    assert probs(news.build(snap, CFG, {"w": it})["w"]) == [0.0, CFG["news"]["out_return_p"], CFG["news"]["out_return_p"]]


def test_no_projection_or_no_return_date_stays_out():
    snap, it = setup(proj={WED: 0.0, THU: 0.0, SAT: 0.0})
    adj = news.build(snap, CFG, {"w": it}).get("w")
    assert adj is None or probs(adj) == [0.0, 0.0, 0.0]
    snap, it = setup(ret=None)
    adj = news.build(snap, CFG, {"w": it}).get("w")
    assert adj is None or probs(adj) == [0.0, 0.0, 0.0]


def test_suspension_is_never_scoped():
    snap, it = setup(status="Sus")
    adj = news.build(snap, CFG, {"w": it}).get("w")
    assert adj is None or probs(adj)[1:] == [0.0, 0.0]
