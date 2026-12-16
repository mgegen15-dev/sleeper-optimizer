"""F4-F6: the AI headline read (model/news_llm.py)."""
from datetime import datetime, timezone
from types import SimpleNamespace

from data import news
from data.news import NewsItem
from model import news_llm
from tests.test_news_llm import CFG, FakeClient, calls, setup


def test_f4_call_about_a_game_he_is_not_listed_for_is_not_applied_to_tonight():
    """'Out Sunday' (a date that is not one of his remaining games this week, e.g. next week's game or a wrong
    date) must not zero TONIGHT's game."""
    snap, book = setup()                                   # 1380 (MIA): only unstarted game is tonight 11-27
    c = calls(dict(sleeper_player_id="1380", game_date="2026-11-30", p_play=0.0, minutes_factor=1.0,
                   confidence="high", reason="will rest Monday"))
    news_llm.run(snap, CFG, book, {}, "pregame", client=FakeClient(c))
    m, _ = news.game_model(book, "1380", snap.team_games["MIA"][2])
    assert m.p_play == 0.97


def test_f5_headline_about_another_player_with_the_same_last_name_is_not_attributed():
    snap, book = setup()
    pid = next(p for r in snap.rosters for p in r["players"] if len(news.name_key(snap.players[p]["last_name"])) > 4)
    me = snap.players[pid]
    other = f"Zzyzx {me['last_name']}"
    snap.players = dict(snap.players, zz=dict(first_name="Zzyzx", last_name=me["last_name"], team="LAL"))
    feed = {"articles": [{"published": snap.now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                          "headline": f"{other} ruled out tonight", "description": "fractured thumb"}]}
    prompt = news_llm.build_prompt(snap, CFG, book, news_llm.candidates(snap, CFG, book), feed)
    block = next(b for b in prompt.split("\n\n") if b.startswith(f"id={pid} "))
    assert "ruled out tonight" not in block, block.splitlines()[0][:20]


def test_f6_undated_espn_item_does_not_kill_the_ai_step():
    snap, book = setup()
    book.news_items = {"1380": NewsItem("x", "MIA", "Day-To-Day", None, None, "sore knee", "", None)}
    fc = FakeClient(calls())
    status, notes = news_llm.run(snap, CFG, book, {}, "pregame", client=fc)   # main.analyse catches the TypeError -> "failed"
    assert status == "ok" and fc.n == 1
