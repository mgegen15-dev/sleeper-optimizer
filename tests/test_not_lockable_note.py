"""The 'not lockable' assumption names the game, not 'current game' (open item 4c). Synthetic data only."""
from types import SimpleNamespace as NS

from data.eligibility import not_lockable_note


def _snap():
    games = [NS(game_id="g1", date="2030-01-03"), NS(game_id="g2", date="2030-01-05")]
    return NS(pname=lambda p: "Gamma Tester", players={"z9": {"team": "AAA"}}, week_games=lambda team, w=None: games)


def test_names_the_earlier_game_not_tonights():
    note = not_lockable_note(_snap(), "z9", {"g1"}, False)
    assert note == "Gamma Tester: 01-03 game not lockable (seen benched after tip)"
    assert "current game" not in note


def test_manual_star_means_whole_week():
    assert not_lockable_note(_snap(), "z9", {"*"}, True) == "Gamma Tester: no game this week can be locked (manual)"


def test_unknown_game_id_falls_back():
    assert "an earlier game" in not_lockable_note(_snap(), "z9", {"gX"}, False)
