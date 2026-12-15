"""Dec 14 2026 review: a starter listed Out at 5 PM still had a ~26-pt Sleeper projection for that night,
played and scored 38. Every Out without a projection sat. When the two sources disagree, the engine treats it
as a coin flip with a 'check before tip' line instead of a certain DNP. Synthetic data only."""
from datetime import datetime
from zoneinfo import ZoneInfo

import yaml

import main as M
from data import news
from data.loader import Game, GameLog, Snapshot
from model.distributions import ModelBook

TZ = ZoneInfo("America/Chicago")
CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
D = "2026-11-27"
PLAYERS = {
    "a": dict(first_name="Al", last_name="Pha", team="AAA", injury_status="Out", fantasy_positions=["G"]),
    "b": dict(first_name="Bo", last_name="Beta", team="BBB", injury_status="Out", fantasy_positions=["G"]),
    "c": dict(first_name="Cy", last_name="Gam", team="CCC", injury_status="Sus", fantasy_positions=["G"]),
}


def setup(proj):
    tg = {t: [Game(f"{t}-{D}", D, 6, t, "OPP", True, tip=datetime.fromisoformat(f"{D}T19:00").replace(tzinfo=TZ))]
          for t in ("AAA", "BBB", "CCC")}
    logs = {p: [GameLog(p, f"2026-11-{d:02d}", 5, PLAYERS[p]["team"], "OPP", 30.0) for d in range(10, 20)] for p in PLAYERS}
    league = dict(roster_positions=["UTIL"], scoring_settings={}, settings={})
    snap = Snapshot(datetime.fromisoformat(f"{D}T17:00").replace(tzinfo=TZ), "2026", 6, league, [], [], {}, PLAYERS, logs,
                    proj, tg, [])
    book = ModelBook(logs, PLAYERS, proj, CFG)
    book.today = D
    return snap, book, tg


def test_out_with_projection_is_a_coin_flip_not_a_dnp():
    snap, book, tg = setup({"a": {D: 26.0}, "b": {D: 0.0}, "c": {D: 26.0}})
    book.news = {}
    pa, _ = M.tonight_p_play(snap, book, "a", D)
    pb, _ = M.tonight_p_play(snap, book, "b", D)
    pc, _ = M.tonight_p_play(snap, book, "c", D)
    assert pa == CFG["model"]["out_but_projected_p"] and pa > M.RULED_OUT_P   # sources disagree -> can be seated
    assert pb == 0.0                                                          # Out and projected 0 -> out
    assert pc == 0.0                                                          # suspensions are never overridden
    assert news.game_model(book, "c", tg["CCC"][0])[0].p_play == 0.0          # ...in the planner either
    assert news.is_status_conflict(book, "a", tg["AAA"][0]) and not news.is_status_conflict(book, "b", tg["BBB"][0])
    m, _ = news.game_model(book, "a", tg["AAA"][0])
    assert m.p_play == CFG["model"]["out_but_projected_p"]


def test_dated_ruled_out_note_beats_projection():
    snap, book, tg = setup({"a": {D: 26.0}})
    book.news = {"a": news.NewsAdj("a", "espn", "Out", base_p=0.0, per_date={D: {"p": 0.0}})}
    book._news_cache = {}
    assert M.tonight_p_play(snap, book, "a", D)[0] == 0.0
    assert news.game_model(book, "a", tg["AAA"][0])[0].p_play == 0.0


def test_only_tonight_and_any_other_out_source_wins():
    snap, book, tg = setup({"a": {D: 26.0}})
    book.today = "2026-11-26"                                    # the game is tomorrow: no override
    book.news = {}
    assert news.game_model(book, "a", tg["AAA"][0])[0].p_play == 0.0
    book.today = D
    book._news_cache = {}
    book.news = {"a": news.NewsAdj("a", "espn", "Out", base_p=0.0)}            # ESPN also says Out
    assert news.game_model(book, "a", tg["AAA"][0])[0].p_play == 0.0
    book._news_cache = {}
    book.news = {"a": news.NewsAdj("a", "llm", "Out", per_date={D: {"p": 0.1}})}  # AI: ruled out tonight
    assert news.game_model(book, "a", tg["AAA"][0])[0].p_play == 0.0
    assert M.tonight_p_play(snap, book, "a", D)[0] == 0.0
