"""A stat line from a game still in progress must not enter the model as a finished game (audit open item)."""
from data.loader import Game, GameLog
from model.distributions import completed_logs


def _games(started, final):
    return {"AAA": [Game("g1", "2026-12-01", 7, "AAA", "BBB", True, started=True, final=True),
                    Game("g2", "2026-12-03", 7, "AAA", "CCC", True, started=started, final=final)]}


LOGS = {"p": [GameLog("p", "2026-12-01", 7, "AAA", "BBB", 30.0), GameLog("p", "2026-12-03", 7, "AAA", "CCC", 4.0)]}


def test_live_partial_line_is_dropped():
    out = completed_logs(LOGS, _games(started=True, final=False))
    assert [g.date for g in out["p"]] == ["2026-12-01"]


def test_final_line_is_kept():
    out = completed_logs(LOGS, _games(started=True, final=True))
    assert [g.date for g in out["p"]] == ["2026-12-01", "2026-12-03"]


def test_live_partial_no_longer_drags_the_mean():
    import yaml
    from model.distributions import ModelBook
    cfg = yaml.safe_load(open("config.yaml"))
    players = {"p": {"fantasy_positions": ["PG"], "team": "AAA"}}
    live = _games(started=True, final=False)
    with_partial = ModelBook(LOGS, players, {}, cfg).get("p").mu
    clean = ModelBook(completed_logs(LOGS, live), players, {}, cfg).get("p").mu
    assert clean > with_partial
