"""Self-review loop: journaled forecasts are graded against final results; the report round-trips encrypted."""
from types import SimpleNamespace as NS

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from data.loader import Game, GameLog
from optimize import journal as jr


def _snap():
    games = {"AAA": [Game("g1", "2026-12-01", 7, "AAA", "BBB", True, final=True, started=True),
                     Game("g2", "2026-12-03", 7, "AAA", "CCC", True, final=True, started=True)]}
    logs = {"1": [GameLog("1", "2026-12-01", 7, "AAA", "BBB", 45.0)],           # played g1, DNP g2
            "2": [GameLog("2", "2026-12-01", 7, "AAA", "BBB", 10.0), GameLog("2", "2026-12-03", 7, "AAA", "CCC", 12.0)]}
    snap = NS(players={"1": {"team": "AAA"}, "2": {"team": "AAA"}}, logs=logs, team_games=games,
              stat_dates={("AAA", "2026-12-01"), ("AAA", "2026-12-03")}, week=7, now=__import__("datetime").datetime(2026, 12, 5, 9))
    snap.week_games = lambda team, week=None: [g for g in games.get(team, []) if week is None or g.week == week]
    snap.pname = lambda p: f"P{p}"
    return snap


def _state():
    pred = lambda p, mu: dict(p=p, mu=mu, sd=8.0, status=None, mine=True, tip="2026-12-01T19:00:00-06:00")
    return {"pregame_sent": ["2026-12-01"], "journal": [dict(
        at="2026-12-01T17:00:00-06:00", mode="pregame", week=7, lineup_date="2026-12-01",
        lineup=[dict(slot="G", pid="1", note="")], locks=[], preds={"1|2026-12-01": pred(0.97, 20.0), "2|2026-12-01": pred(0.97, 10.0)}),
        dict(at="2026-12-03T17:00:00-06:00", mode="pregame", week=7, lineup_date="2026-12-03",
             lineup=[dict(slot="G", pid="1", note="")], locks=[dict(pid="2", x=10.0, choice="hold", next_date="2026-12-03")],
             preds={"1|2026-12-03": dict(pred(0.95, 20.0), tip="2026-12-03T19:00:00-06:00")})]}


def test_review_grades_forecasts_and_flags_mistakes():
    rep = jr.review(_snap(), {}, _state(), today="2026-12-05")
    s = rep["summary"]
    assert s["n_forecasts"] == 3 and s["n_played"] == 2
    kinds = [i["kind"] for i in rep["issues"]]
    assert "started_dnp" in kinds            # P1 was in tonight's lineup on 12-03 and didn't play
    assert "confident_dnp" in kinds          # ...with p_play 0.95
    assert "big_miss" in kinds               # 45 vs 20 +/- 8
    lk = next(i for i in rep["issues"] if i["kind"] == "lock_call")
    assert lk["later"] == [12.0] and lk["hindsight_best"] == "ride"
    assert rep["delivery"]["pregame_missed"] == ["2026-12-03"]


def test_forecast_after_tip_is_ignored():
    st = _state()
    st["journal"][1]["preds"]["1|2026-12-03"]["tip"] = "2026-12-03T16:00:00-06:00"   # email sent after tip
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert rep["summary"]["n_forecasts"] == 2


def test_report_encryption_round_trip():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = k.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    priv = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    blob = jr.encrypt_report({"a": [1, 2]}, pub)
    assert b'"a"' not in blob
    assert jr.decrypt_report(blob, priv) == {"a": [1, 2]}


def test_record_trims_old_entries():
    st = {"journal": [dict(at="2026-11-01T10:00:00-06:00")]}
    jr.record(st, dict(at="2026-12-05T10:00:00-06:00"))
    assert [e["at"][:10] for e in st["journal"]] == ["2026-12-05"]


def test_known_ruled_out_placeholder_is_not_flagged_as_started_dnp():
    st = _state()
    st["journal"][1]["preds"]["1|2026-12-03"]["p"] = 0.0
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert "started_dnp" not in [i["kind"] for i in rep["issues"]]


def test_near_exact_pre_tip_hit_is_not_flagged():
    st = _state()
    st["journal"][0]["at"] = "2026-12-01T18:00:00-06:00"
    st["journal"][0]["preds"]["2|2026-12-01"]["mu"] = 10.1          # actual 10.0: suspiciously exact
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    leaks = [i for i in rep["issues"] if i["kind"] == "possible_leak"]
    assert leaks == []                     # tip known and before the email: a close hit is just luck


def test_same_day_forecast_with_unknown_tip_is_flagged():
    st = _state()
    st["journal"][0]["at"] = "2026-12-01T18:00:00-06:00"
    st["journal"][0]["preds"]["1|2026-12-01"]["tip"] = None
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert "1" in [i["pid"] for i in rep["issues"] if i["kind"] == "possible_leak"]


def _bucket_state(n, p, played_every):
    preds, logs = {}, {}
    games = {"AAA": []}
    for i in range(n):
        d = f"2026-11-{(i % 28) + 1:02d}"
        pid = f"x{i}"
        preds[f"{pid}|{d}"] = dict(p=p, mu=20.0, sd=8.0, status="GTD", mine=True, tip=f"{d}T19:00:00-06:00")
        if i % played_every == 0:
            logs[pid] = [GameLog(pid, d, 7, "AAA", "BBB", 20.0)]
        else:
            logs[pid] = [GameLog(pid, "2026-12-04", 7, "AAA", "BBB", 20.0)]   # later log => DNP on d
    snap = _snap()
    snap.players = {f"x{i}": {"team": "AAA"} for i in range(n)}
    snap.logs = logs
    st = {"journal": [dict(at="2026-11-01T10:00:00-06:00", mode="pregame", week=7, lineup_date=None, lineup=[], locks=[], preds=preds)]}
    return snap, st


def test_calibration_drift_flagged_only_with_enough_evidence():
    snap, st = _bucket_state(30, 0.45, 1)          # predicted 45% to play, all 30 played
    kinds = [i for i in jr.review(snap, {}, st, today="2026-12-05")["issues"] if i["kind"] == "calibration_drift"]
    assert kinds and kinds[0]["status"] == "gtd"
    snap, st = _bucket_state(6, 0.45, 1)           # same miss on 6 games: noise, no flag
    assert not [i for i in jr.review(snap, {}, st, today="2026-12-05")["issues"] if i["kind"] == "calibration_drift"]


def test_sent_email_with_contradiction_becomes_review_issue():
    st = _state()
    st["journal"][0]["contradictions"] = ["P1: told both to stay in and to come out"]
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert [i["detail"] for i in rep["issues"] if i["kind"] == "contradiction"] == ["P1: told both to stay in and to come out"]



def test_hold_counts_as_ride_when_grading_lock_calls():
    """Dec 16 review: a 'hold' call (keep riding) graded against hindsight 'ride' looked like a mismatch."""
    rep = jr.review(_snap(), {}, _state(), today="2026-12-05")
    lk = next(i for i in rep["issues"] if i["kind"] == "lock_call")
    assert lk["choice"] == "hold" and lk["hindsight_best"] == "ride" and lk["matched"] is True


def test_early_email_corrected_before_tip_is_not_a_started_dnp():
    """Dec 17 review: the 3 AM email started a guard (no tag yet); news ruled him out at noon and the 1 PM
    status-change email kept him only as a known placeholder (p 0). Only the last email for a date is graded."""
    st = _state()
    late = dict(st["journal"][1], at="2026-12-03T17:30:00-06:00",
                preds={"1|2026-12-03": dict(st["journal"][1]["preds"]["1|2026-12-03"], p=0.0)})
    st["journal"].append(late)
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert "started_dnp" not in [i["kind"] for i in rep["issues"]]


def test_last_email_still_flagged_when_it_was_wrong():
    st = _state()
    early = dict(st["journal"][1], at="2026-12-03T03:00:00-06:00",
                 preds={"1|2026-12-03": dict(st["journal"][1]["preds"]["1|2026-12-03"], p=0.0)})
    st["journal"].insert(1, early)            # early email knew; the later one (p 0.95) is the one he acted on
    rep = jr.review(_snap(), {}, st, today="2026-12-05")
    assert [i["email_at"] for i in rep["issues"] if i["kind"] == "started_dnp"] == ["2026-12-03T17:00:00-06:00"]
