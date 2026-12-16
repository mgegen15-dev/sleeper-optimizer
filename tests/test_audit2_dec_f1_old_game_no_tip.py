"""F1 (sibling of the Powell incident): two days after a game the loader no longer has its tip time
(data/loader.py only fetches ESPN tips for dates >= yesterday), and optimize/lock.py played_as_starter() then
assumes an 11:00 AM tip. A daytime look with him on the bench (listed Out), before he was started for the real
7 PM tip, is read as "benched at tip": his counting score is wiped ("played on the bench (doesn't count)")."""
from optimize.lock import infer_slots, played_as_starter
from tests.test_locks import make_snap, t


def _snap():
    snap = make_snap(now=t("2026-11-27", 12))            # Friday; Jerome's 50.0 is from Wednesday 11/25 (7 PM tip)
    snap.my_rid = 10
    g = next(g for g in snap.team_games["MEM"] if g.date == "2026-11-25")
    g.tip = None                                          # as loaded on Friday: tips only for yesterday onward
    # Wed: on the bench all day (10:00-17:00 looks), started at 18:00, in the lineup at every run since
    snap.lineup_obs = [(t("2026-11-25", 10), {"1380"}), (t("2026-11-25", 17), {"1380"}),
                       (t("2026-11-25", 18), {"1380", "2090"}), (t("2026-11-27", 11), {"1380", "2090"})]
    snap.lineup_spans = [(t("2026-11-25", 10), t("2026-11-25", 17), {"1380"}),
                         (t("2026-11-25", 18), t("2026-11-27", 11), {"1380", "2090"})]
    return snap, g


def test_daytime_bench_look_is_not_proof_when_tip_time_is_unknown():
    snap, g = _snap()
    assert played_as_starter(snap, "2090", g) is not False


def test_counting_score_survives_two_days_later():
    snap, _ = _snap()
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert s.x == 50.0 and s.open_decision               # Sleeper counts 50.0; it must stay a lock/ride call


def test_bench_sighting_after_the_game_day_still_forfeits():
    snap, g = _snap()
    snap.lineup_obs.insert(3, (t("2026-11-26", 9), {"1380"}))     # benched Thursday morning, re-started later
    assert played_as_starter(snap, "2090", g) is False
