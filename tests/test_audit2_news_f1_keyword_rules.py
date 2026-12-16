"""F1: keyword rules read a recap / comparison / another player's status as the player's status for tonight."""
import pytest
from tests.test_news import _one

FRI = "2026-11-27"   # note written Friday midday; Friday is the next game


def p(txt, status="Day-To-Day"):
    return _one(txt, status=status).params(FRI, 0.97)[0]


def test_cleared_after_being_out_is_not_ruled_out():
    # Kyrie-shaped: cleared tonight, the note recaps the absence
    assert p("Irving (thumb) is available for Friday's game after being out for the last three games.") >= 0.9


def test_upgraded_from_doubtful_to_probable_is_probable():
    assert p("Irving (thumb) has been upgraded from doubtful to probable for Friday's game.") == 0.9


def test_no_longer_questionable_will_play():
    assert p("Irving (thumb) is no longer listed as questionable and will play Friday.") >= 0.9


def test_teammate_ruled_out_is_not_this_player():
    assert p("With Luka Doncic ruled out, Irving (thumb, questionable) could see more usage Friday.") == 0.6


@pytest.mark.parametrize("txt", ["Irving (thumb) will miss Friday's game.", "Irving (thumb) will sit out Friday's game.",
                                 "Irving (thumb) is out Friday."])
def test_plain_out_wordings_on_a_day_to_day_item(txt):
    assert p(txt) == 0.0


def test_existing_behaviour_kept():
    assert p("Irving (thumb) has been ruled out for Friday's game.") == 0.0
    assert p("Irving has not been ruled out.") == 0.6
    assert p("Irving (thumb) is questionable for Friday's game.") == 0.6
    assert p("Irving is expected to play Friday.", status="Out") == 0.0
