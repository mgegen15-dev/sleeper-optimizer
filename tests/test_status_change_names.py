"""A status-change email must say who changed (open item 5). Synthetic data only."""
from types import SimpleNamespace as NS

import main


def _snap():
    names = {"q1": "Alpha Tester", "q2": "Beta Tester"}
    return NS(pname=lambda pid: names.get(pid, pid))


def test_lines_name_ruled_out_and_cleared_players():
    lines = main.status_change_lines(_snap(), ["q1:2030-01-05", "q2:2030-01-05:up"])
    assert lines[0].startswith("STATUS CHANGE: Alpha Tester has been ruled out for 2030-01-05")
    assert lines[1].startswith("STATUS CHANGE: Beta Tester is no longer listed Out for 2030-01-05")


def test_bad_keys_are_skipped():
    assert main.status_change_lines(_snap(), ["junk", None]) == []


def test_email_puts_status_change_first_in_text_and_html():
    from report import email as em
    from tests.test_score_crosscheck import _ctx
    ctx = _ctx()
    ctx["status_change"] = ["STATUS CHANGE: Alpha Tester has been ruled out for 2030-01-05 since the last email; "
                            "the lineup below replaces him."]
    assert em.text(ctx).splitlines()[0].startswith("STATUS CHANGE: Alpha Tester")
    h = em.html(ctx)
    assert h.index("STATUS CHANGE") < h.index("chance you win this week")
