"""The daily review grades weekly win odds, not only player forecasts. Synthetic data only."""
from optimize.journal import grade_win_odds


def _state():
    return {"calib": {"weeks": {
        "3": {"outcome": 1.0, "points": [{"ours": 0.6, "sleeper": 0.5}, {"ours": 0.9, "sleeper": 0.7}]},
        "4": {"outcome": 0.0, "points": [{"ours": 0.7, "sleeper": 0.6}, {"ours": 0.85, "sleeper": 0.6}]},
        "5": {"points": [{"ours": 0.5, "sleeper": 0.5}]},          # not settled yet: not graded
    }}}


def test_per_week_rows_and_overall():
    g = grade_win_odds(_state())
    assert [w["week"] for w in g["weeks"]] == [3, 4]
    w3, w4 = g["weeks"]
    assert abs(w3["brier_ours"] - ((0.4 ** 2 + 0.1 ** 2) / 2)) < 1e-9
    assert abs(w4["sum_sq_ours"] - round(0.7 ** 2 + 0.85 ** 2, 3)) < 1e-9
    assert g["overall"]["weeks"] == 2 and g["overall"]["n"] == 4


def test_confident_wrong_week_is_flagged_once():
    g = grade_win_odds(_state())
    assert [(i["kind"], i["week"]) for i in g["issues"]] == [("confident_wrong_week", 4)]


def test_empty_state():
    g = grade_win_odds({})
    assert g["weeks"] == [] and g["issues"] == []
