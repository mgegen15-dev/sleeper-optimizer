"""News rule fixes from the engine audit: negated availability, Out beats a note keyword, past-game weekdays."""
from datetime import datetime
from zoneinfo import ZoneInfo

from data import news
from tests.test_news import TZ, _one


def test_not_expected_to_play_is_ruled_out():
    a = _one("Irving (ankle) is not expected to play Saturday against the Spurs.")
    assert a.params("2026-11-28", 0.97)[0] <= 0.2
    for txt in ("Irving won't be available Saturday.", "Irving is not available Saturday.",
                "Irving isn't expected to be available Saturday."):
        assert _one(txt).params("2026-11-28", 0.97)[0] == 0.0, txt
    assert _one("Irving is expected to play Saturday.").params("2026-11-28", 0.97)[0] == 0.95
    assert _one("Irving hasn't been cleared yet, questionable Saturday.").params("2026-11-28", 0.97)[0] == 0.6


def test_out_status_not_raised_by_note():
    a = _one("Irving (hamstring) won't be available Saturday against the Spurs.", status="Out")
    assert a.params("2026-11-28", 0.97)[0] == 0.0
    a = _one("Irving (hamstring) is expected to play Saturday.", status="Out")
    assert a.params("2026-11-28", 0.97)[0] == 0.0
    # Sleeper Out (p0 = 0) with no ESPN status: a per-date rule can't raise it either; a returnDate ends ESPN's Out
    assert news.NewsAdj("x", "espn", "", per_date={"2026-11-28": {"p": 0.95}}).params("2026-11-28", 0.0)[0] == 0.0
    adj = news.NewsAdj("x", "espn", "Out", base_p=0.0, until="2026-11-28", per_date={"2026-11-28": {"p": 0.95}})
    assert adj.params("2026-11-28", 0.97)[0] == 0.95


def test_past_game_weekday_is_not_the_target():
    a = _one("Irving (knee) missed Sunday's game but is listed as probable for Saturday's game against Phoenix.")
    assert a.params("2026-11-28", 0.97)[0] == 0.9
    at = datetime(2026, 11, 27, 18, 0, tzinfo=ZoneInfo("UTC"))      # Friday
    assert news.target_date("Irving (left ankle) is questionable for Saturday.", at, TZ, []) == "2026-11-28"
    assert news.target_date("Irving sat out Wednesday's game.", at, TZ, []) is None
    assert news.target_date("Irving will be held out Sunday.", at, TZ, []) == "2026-11-29"
