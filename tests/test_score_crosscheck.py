"""Engine vs Sleeper score cross-check (Dec 19 2026: the engine had no counting score for a starter Sleeper credited
35, and the email told the user to bench him). Anonymised synthetic data: no real names or ids."""
import copy
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import yaml

import main as M
from data.loader import Game, GameLog, Snapshot
from optimize import consistency as cons
from optimize import journal as jr
from optimize import scorecheck as scc
from optimize.lock import SlotState
from report import email as em

TZ = ZoneInfo("America/Chicago")
CFG = yaml.safe_load(open(os.path.join(os.path.dirname(M.__file__), "config.yaml"), encoding="utf-8"))
CFG["locks"]["ineligible"] = {}
CFG["sims"]["n_week"] = 2000

PLAYERS = {
    "a1": dict(first_name="Alf", last_name="Anchor", team="TA", fantasy_positions=["PF"], position="PF"),
    "a2": dict(first_name="Ben", last_name="Banked", team="TB", fantasy_positions=["SG"], position="SG"),
    "a3": dict(first_name="Cal", last_name="Comer", team="TC", fantasy_positions=["SF"], position="SF"),
    "a4": dict(first_name="Dov", last_name="Depth", team="TD", fantasy_positions=["PG"], position="PG"),
    "o1": dict(first_name="Opp", last_name="Uno", team="TE", fantasy_positions=["PF"], position="PF"),
    "o2": dict(first_name="Opp", last_name="Dos", team="TF", fantasy_positions=["PG"], position="PG"),
}
BANKED = "Ben Banked"


def t(d, hh, mm=0):
    return datetime.fromisoformat(f"{d}T{hh:02d}:{mm:02d}").replace(tzinfo=TZ)


def games(team, spec):
    return [Game(f"{team}{i}", d, 6, team, "XXX", True, tip=t(d, hh), started=st, final=fin)
            for i, (d, hh, st, fin) in enumerate(spec)]


def make_snap(sleeper_pts=(0.0, 35.0), stale_look=True, a2_live=False):
    """a2 played the 11-25 game (35.0, final) and Sleeper credits him 35.0 in UTIL. A stale lineup look 15 minutes
    before that tip has him on the bench, so the engine thinks the game didn't count. a3 plays tonight."""
    tg = {
        "TA": games("TA", [("2026-11-28", 18, False, False)]),
        "TB": games("TB", [("2026-11-25", 19, True, True), ("2026-11-29", 19, False, False)]
                    + ([("2026-11-27", 11, True, False)] if a2_live else [])),
        "TC": games("TC", [("2026-11-27", 20, False, False)]),
        "TD": games("TD", [("2026-11-27", 20, False, False)]),
        "TE": games("TE", [("2026-11-27", 18, False, False)]),
        "TF": games("TF", [("2026-11-28", 18, False, False)]),
    }
    for v in tg.values():
        v.sort(key=lambda g: g.date)
    rng = np.random.default_rng(3)
    logs = {pid: [GameLog(pid, f"2026-11-{d:02d}", 5, PLAYERS[pid]["team"], "XXX", float(max(5, rng.normal(b, 8))))
                  for d in range(10, 22)]
            for pid, b in [("a1", 40), ("a2", 30), ("a3", 30), ("a4", 20), ("o1", 40), ("o2", 35)]}
    logs["a2"].append(GameLog("a2", "2026-11-25", 6, "TB", "XXX", 35.0))
    league = dict(roster_positions=["UTIL", "UTIL", "BN", "BN", "BN"], scoring_settings={"pts": 1.0},
                  settings={"waiver_clear_days": 2})
    rosters = [dict(roster_id=10, players=["a1", "a2", "a3", "a4"], reserve=[], owner_id="u", settings={}),
               dict(roster_id=8, players=["o1", "o2"], reserve=[], owner_id="v", settings={})]
    matchups = {6: [dict(roster_id=10, matchup_id=1, starters=["a1", "a2"], starters_points=list(sleeper_pts),
                         points=sum(sleeper_pts)),
                    dict(roster_id=8, matchup_id=1, starters=["o1", "o2"], starters_points=[0.0, 0.0], points=0.0)]}
    snap = Snapshot(t("2026-11-27", 12), "2026", 6, league, rosters, [], matchups, PLAYERS, logs, {}, tg, [])
    snap.stat_dates = {(g.team, g.date) for gs in tg.values() for g in gs if g.final}
    look = {"a1"} if stale_look else {"a1", "a2"}
    snap.lineup_obs = [(t("2026-11-25", 18, 45), look), (t("2026-11-27", 11), {"a1", "a2"})]
    return snap


def st(i, pid, x, slot="UTIL", **kw):
    return SlotState(i, slot, pid, x=x, **kw)


# ---------------------------------------------------------------------------------------- cross_check (pure)
def test_mismatch_detected_engine_none_vs_sleeper_35():
    snap = make_snap()
    out = scc.cross_check(snap, [st(0, "a1", None), st(1, "a2", None)], 10, 6)
    assert len(out) == 1
    m = out[0]
    assert (m["pid"], m["slot"], m["engine"], m["sleeper"]) == ("a2", "UTIL", None, 35.0)


def test_mismatch_detected_when_values_differ():
    out = scc.cross_check(make_snap(), [st(0, "a1", None), st(1, "a2", 30.0)], 10, 6)
    assert [(m["pid"], m["engine"], m["sleeper"]) for m in out] == [("a2", 30.0, 35.0)]


def test_no_false_alarm_when_equal_within_tolerance_or_slot_empty():
    snap = make_snap()
    assert scc.cross_check(snap, [st(0, "a1", None), st(1, "a2", 35.04)], 10, 6) == []
    snap.matchups[6][0]["starters"] = ["0", "a2"]
    assert scc.cross_check(snap, [st(0, None, None), st(1, "a2", 35.0)], 10, 6) == []


def test_engine_score_that_sleeper_shows_as_zero_is_flagged_unless_live():
    snap = make_snap(sleeper_pts=(0.0, 0.0))
    out = scc.cross_check(snap, [st(0, "a1", None), st(1, "a2", 35.0)], 10, 6)
    assert [(m["pid"], m["engine"], m["sleeper"]) for m in out] == [("a2", 35.0, 0.0)]
    live = make_snap(sleeper_pts=(0.0, 0.0), a2_live=True)
    assert scc.cross_check(live, [st(0, "a1", None), st(1, "a2", 35.0)], 10, 6) == []


def test_in_progress_game_with_no_engine_score_is_not_a_mismatch():
    snap = make_snap(a2_live=True)            # Sleeper's number is the live game; the engine leaves x None on purpose
    assert scc.cross_check(snap, [st(0, "a1", None), st(1, "a2", None)], 10, 6) == []


# ---------------------------------------------------------------------------------------- holds + email
def _ctx():
    from tests.test_email import BASE
    ctx = copy.deepcopy(BASE)
    ctx.update(read_at="12:00 PM",
               lineup=[dict(slot="UTIL", player="Alf Anchor", was="", game="vs X", tip="6:00PM", lock="", note=""),
                       dict(slot="UTIL", player="Cal Comer", was=BANKED, game="vs Y", tip="8:00PM", lock="", note="")],
               players=[dict(group="OPEN", slot="UTIL", name="Alf Anchor", pill="RIDE", pts=None, reason="Next game."),
                        dict(group="OPEN", slot="UTIL", name=BANKED, pill="RIDE", pts=None, reason="Next game Sun.")],
               move_cards=[dict(text=f"Move Cal Comer into UTIL, {BANKED} to bench (Sleeper shows no score for him in "
                                     "this slot as of 12:00 PM)", dpwin=None)],
               dont=[f"Swap Dov Depth in for {BANKED} (UTIL): benching Banked throws away his 35.0 score for good.",
                     "Swap Dov Depth in for Alf Anchor (UTIL): benching Anchor throws away his 20.0 score for good."],
               do_now=[], assumptions=[])
    cons.reconcile(ctx)
    return ctx


MM = [dict(pid="a2", slot="UTIL", index=1, engine=None, sleeper=35.0, reason="engine has no score")]


def test_sit_tonight_wording_says_what_sleeper_shows():
    row = next(r for r in _ctx()["players"] if r["name"] == BANKED)
    assert row["pill"] == "SIT TONIGHT"
    assert "Sleeper shows no score for him in this slot as of 12:00 PM" in row["reason"]
    assert "on record" not in row["reason"]


def test_zero_score_is_not_treated_like_none():
    from tests.test_email import BASE
    ctx = dict(copy.deepcopy(BASE), read_at="12:00 PM", move_cards=[], do_now=[], assumptions=[],
               lineup=[dict(slot="UTIL", player="Cal Comer", was=BANKED, game="vs Y", tip="8:00PM", lock="", note="")],
               players=[dict(group="OPEN", slot="UTIL", name=BANKED, pill="RIDE", pts=0.0, reason="x")])
    cons.reconcile(ctx)
    assert ctx["players"][0]["pill"] == "BENCH" and ctx["players"][0]["reason"].endswith("Forfeits his 0.0.")


def test_bench_card_dont_line_and_row_are_held_for_flagged_player():
    ctx = _ctx()
    lineup_before = copy.deepcopy([{k: v for k, v in r.items()} for r in ctx["lineup"]])
    scc.apply(ctx, make_snap(), MM)
    assert not any("to bench" in c["text"] for c in ctx["move_cards"])
    held = [c for c in ctx["move_cards"] if c.get("kind") == "held"]
    assert len(held) == 1 and BANKED in held[0]["text"]
    assert not any("throws away" in d and BANKED in d for d in ctx["dont"])
    assert any("Anchor" in d for d in ctx["dont"])                        # other players' DON'T lines stay
    assert any(d.startswith(f"bench {BANKED}: held") for d in ctx["dont"])
    row = next(r for r in ctx["players"] if r["name"] == BANKED)
    assert row["pill"] == "HELD" and "SIT TONIGHT" not in row["pill"]
    # the priced plan is never edited: same players, same slots; only a held note is added
    assert [(r["slot"], r["player"], r["was"]) for r in ctx["lineup"]] == [(r["slot"], r["player"], r["was"]) for r in lineup_before]
    assert ctx["lineup"][1]["held"].startswith("HELD")
    assert cons.contradictions(ctx) == []


def test_email_shows_warning_first_in_text_and_html():
    ctx = _ctx()
    scc.apply(ctx, make_snap(), MM)
    want = f"SCORE CHECK FAILED: engine has no score for {BANKED} (UTIL), Sleeper credits 35.0 - don't bench him until this is fixed"
    txt = em.text(ctx)
    assert txt.splitlines()[0] == want
    h = em.html(ctx)
    assert want.replace("'", "&#x27;") in h
    assert h.index("SCORE CHECK FAILED") < h.index("chance you win this week")
    assert "[HELD]" in txt and "HELD: score check failed" in txt


def test_no_warning_without_mismatch():
    ctx = _ctx()
    scc.apply(ctx, make_snap(), [])
    assert "SCORE CHECK FAILED" not in em.text(ctx) and "SCORE CHECK FAILED" not in em.html(ctx)
    assert ctx["score_mismatches"] == []


# ---------------------------------------------------------------------------------------- journal
def test_journal_review_emits_score_mismatch():
    snap = make_snap()
    entry = dict(at=snap.now.isoformat(), mode="pregame", label=None, week=6, lineup_date=None, lineup=[], moves=[],
                 locks=[], preds={}, failures=[], contradictions=[], reconciled=[],
                 score_mismatches=[dict(pid="a2", slot="UTIL", engine=None, sleeper=35.0, reason="engine has no score")])
    state = {}
    jr.record(state, entry)
    rep = jr.review(snap, {}, state, today="2026-11-28")
    hits = [i for i in rep["issues"] if i["kind"] == "score_mismatch"]
    assert len(hits) == 1 and hits[0]["pid"] == "a2" and hits[0]["sleeper"] == 35.0 and hits[0]["engine"] is None


# ---------------------------------------------------------------------------------------- end to end
def _analyse(monkeypatch, tmp_path, **kw):
    from data import news as nw
    monkeypatch.setattr(nw, "apply", lambda *a, **k: [])          # no network
    cfg = copy.deepcopy(CFG)
    cfg["cache_dir"] = str(tmp_path)
    cfg["roster_id"] = 10
    snap = make_snap(**kw)
    snap.offline = True
    ctx, me = M.analyse(snap, cfg, "postgame", {}, {})
    return snap, ctx, me


def test_end_to_end_stale_look_no_longer_drops_the_score(monkeypatch, tmp_path):
    """With the lock.py root fix, the Dec 19 stale look can't drop a score Sleeper credits: no alarm needed."""
    _, ctx, me = _analyse(monkeypatch, tmp_path)
    assert me.states[1].x == 35.0 and ctx["score_mismatches"] == []


def test_end_to_end_mismatch_is_caught_held_and_journaled(monkeypatch, tmp_path, capsys):
    """Backstop: if any future engine path drops a credited score, the email warns first and holds the bench."""
    from optimize import lock as lk
    real = lk.infer_slots

    def dropping(*a, **k):
        out = real(*a, **k)
        for s in out:
            if s.pid == "a2":
                s.x, s.open_decision = None, False
        return out
    monkeypatch.setattr(lk, "infer_slots", dropping)
    from optimize import montecarlo as mc
    monkeypatch.setattr(mc, "infer_slots", dropping)
    snap, ctx, me = _analyse(monkeypatch, tmp_path)
    assert me.states[1].pid == "a2" and me.states[1].x is None          # the simulated wrong read
    assert [(m["pid"], m["sleeper"]) for m in ctx["score_mismatches"]] == [("a2", 35.0)]
    txt = em.text(ctx)
    assert txt.startswith(f"SCORE CHECK FAILED: engine has no score for {BANKED} (UTIL), Sleeper credits 35.0")
    assert "SCORE CHECK FAILED" in em.html(ctx)
    assert not any(BANKED in c["text"] and "to bench" in c["text"] for c in ctx.get("move_cards") or [])
    assert not any(r["name"] == BANKED and r["pill"] in ("BENCH", "SIT TONIGHT") for r in ctx["players"])
    assert f"{BANKED} (HELD: keep in)" in ctx["bench_tonight"]
    assert ctx["_journal"]["score_mismatches"][0]["pid"] == "a2"
    out = capsys.readouterr()
    assert BANKED not in out.out + out.err and "35.0" not in out.out + out.err      # CI logs are public


def test_end_to_end_no_alarm_when_engine_agrees(monkeypatch, tmp_path):
    _, ctx, me = _analyse(monkeypatch, tmp_path, stale_look=False)
    assert me.states[1].x == 35.0
    assert ctx["score_mismatches"] == [] and "SCORE CHECK FAILED" not in em.text(ctx)


def test_no_cross_check_against_a_flapping_copy():
    """Dec 19 false alarm: a non-majority copy showed a locked slot at 0; it is no fair referee."""
    from types import SimpleNamespace as NS
    from optimize import scorecheck as sc2
    st = NS(pid="z1", x=32.5, slot="SF", index=0, in_progress=None, next_game=None)
    snap = NS(matchup_meta={9: dict(how="newest live", uncertain=False)})
    assert sc2.cross_check(snap, [st], 10, 9) == []
