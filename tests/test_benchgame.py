from datetime import timedelta

import yaml

from data import eligibility as el
from optimize.lock import infer_slots, played_as_starter
from tests.test_locks import make_snap, t

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
CFG["locks"]["ineligible"] = {}


def test_bench_game_does_not_count_or_lock():
    """A real bench game: Sleeper credits nothing in his slot (starters_points 0). Our looks explain why.
    (This used to give Sleeper 50.0 for him and expect our looks to delete it; Dec 18 2026 showed our looks can be
    wrong, so a score Sleeper credits is never deleted by them - see tests/test_trust_sleeper_score.py.)"""
    state = {"lineup_obs": {"6": [{"t": t("2026-11-26", 12).isoformat(), "starters": ["1380"]},
                                  {"t": t("2026-11-27", 12).isoformat(), "starters": ["1380", "2090"]}]}}
    snap = make_snap()
    snap.matchups[6][0]["starters_points"] = [65.0, 0.0]
    # Jerome's 11/25 game: our first lineup check (after that game) shows him on the BENCH
    el.apply(snap, CFG, state, {"weeks": {}})
    s = {x.pid: x for x in infer_slots(snap, 10)}
    assert s["2090"].x is None and not s["2090"].open_decision and not s["2090"].lockable
    assert "bench" in s["2090"].note
    assert s["1380"].x == 65.0 and s["1380"].open_decision               # starting all along: still counts
    # same looks, but Sleeper credits his 50.0: Sleeper wins on the score; our bench sighting only costs the lock
    snap = make_snap()
    el.apply(snap, CFG, state, {"weeks": {}})
    s = {x.pid: x for x in infer_slots(snap, 10)}["2090"]
    assert s.x == 50.0 and s.open_decision and not s.lockable


def test_played_as_starter_rules():
    snap = make_snap()
    g = next(x for x in snap.team_games["MEM"] if x.date == "2026-11-25")
    snap.lineup_obs = [(g.tip - timedelta(minutes=10), {"2090"}), (g.tip + timedelta(hours=3), {"2090"})]
    assert played_as_starter(snap, "2090", g) is True
    snap.lineup_obs = [(g.tip - timedelta(minutes=10), {"2090"}), (g.tip + timedelta(hours=1), set())]
    assert played_as_starter(snap, "2090", g) is False                    # moved to bench after tip
    snap.lineup_obs = [(g.tip + timedelta(hours=5), {"2090"})]
    assert played_as_starter(snap, "2090", g) is None                     # unknown -> assumed, flagged
    snap.lineup_obs = []
    assert played_as_starter(snap, "2090", g) is None


def test_overturned_swap_becomes_the_rendered_action():
    import main as M
    ctx = dict(move_cards=[dict(text="Move B into UTIL, Y to bench", dpwin=0.03)])
    considered = [dict(slot="UTIL", slot_index=1, occupant="Y", occupant_plays_tonight=True, moved=True,
                       pick=dict(pid="b", name="B", source="bench", drop=None, pwin=0.6),
                       runners_up=[dict(pid="c", name="C", source="bench", drop=None, pwin=0.55, delta=-0.05, tie=False, se=0.002,
                                        reason="lower E tonight")],
                       all_options=[], best_alternative=None, tiebreak=None, sleeper_note=None)]
    M.attach_alternatives(ctx, considered, None)
    # the card describes the pick that was finally planned (B), and its runner-ups are relative to B
    assert ctx["move_cards"][0]["text"].startswith("Move B into") and "C (bench) 55.0% (-5.0" in ctx["move_cards"][0]["also_text"]


def test_matchup_consensus_needs_strict_majority(tmp_path):
    from data.sleeper import SleeperClient
    c = SleeperClient(tmp_path)
    versions = iter([[{"roster_id": 1, "points": a}] for a in (1, 2, 3, 1, 4)])
    c.get = lambda url, fname, max_age_h=0: next(versions)
    c.matchups = lambda lid, w: [{"roster_id": 1, "points": -1}]
    (tmp_path / "matchups").mkdir()
    (tmp_path / "matchups/week_6_stable.json").write_text('[{"roster_id": 1, "points": 9}]')
    assert c.matchups_consensus("L", 6)[0]["points"] == 9                 # 2/5 is not a majority -> last stable
    assert "no majority" in c.failures[-1]
    versions2 = iter([[{"roster_id": 1, "points": a}] for a in (5, 5, 5, 1, 2)])
    c.get = lambda url, fname, max_age_h=0: next(versions2)
    assert c.matchups_consensus("L", 6)[0]["points"] == 5                 # 3/5 majority -> used and saved as stable


def test_waiver_status_instant_until_tip_then_waivers():
    from optimize.waivers import waiver_status
    from tests.test_locks import make_snap, t
    snap = make_snap(now=t("2026-11-27", 17))                 # 5 PM: DEN plays 8 PM tonight
    ws = waiver_status(snap, "2091", {})
    assert ws["instant"] and ws["until"].hour == 20
    snap = make_snap(now=t("2026-11-27", 20, 30))             # after his tip -> on waivers, clears tomorrow
    for g in snap.team_games["DEN"]:
        if g.date == "2026-11-27":
            g.started = True
    snap.league["settings"]["waiver_after_game_start"] = 1
    ws = waiver_status(snap, "2091", {})
    assert not ws["instant"] and str(ws["clears"]) == "2026-11-28"


def test_recent_drop_puts_player_on_waivers():
    from optimize.waivers import waiver_status
    from tests.test_locks import make_snap, t
    snap = make_snap(now=t("2026-11-27", 12))
    snap.transactions = [{"drops": {"2065": 10}, "created": t("2026-11-26", 12).timestamp() * 1000}]
    ws = waiver_status(snap, "2065", {})
    assert not ws["instant"] and str(ws["clears"]) == "2026-11-28"


def test_sleeper_waiver_window_is_authoritative():
    from data.sleeper_private import parse_waiver_clears
    from optimize.waivers import waiver_status
    from tests.test_locks import make_snap, t
    resp = {"data": {"league_players": [
        {"player_id": "2091", "settings": {"waiver_clears_at": t("2026-11-29", 0).timestamp()}},      # dropped: window open
        {"player_id": "2065", "settings": {"waiver_clears_at": t("2026-11-14", 11).timestamp()}},     # old window, expired
        {"player_id": "1380", "settings": {"last_added": 1}}]}}
    snap = make_snap(now=t("2026-11-27", 17))
    snap.waiver_clears = parse_waiver_clears(resp)
    assert set(snap.waiver_clears) == {"2091", "2065"}
    ws = waiver_status(snap, "2091", {})
    assert not ws["instant"] and str(ws["clears"]) == "2026-11-29"
    ws2 = waiver_status(snap, "2065", {})                 # Kenrich-like: expired window, game not started -> instant until tip
    assert ws2["instant"] and ws2["until"].hour == 20


def test_matchup_consensus_per_team_when_copies_all_differ(tmp_path):
    """Dec 14 2026 review: 'no majority and no stable copy; numbers may be off' kept appearing. The flapping
    hits one team per copy, so whole copies rarely match but each team's entry does."""
    from data.sleeper import SleeperClient
    c = SleeperClient(tmp_path)
    (tmp_path / "matchups").mkdir()
    a = [(10, 1), (99, 1), (10, 1), (10, 7), (10, 1)]       # team 1 / team 2 points per copy: every copy differs
    b = [(5, 2), (5, 2), (5, 8), (5, 2), (6, 2)]
    versions = iter([[{"roster_id": 1, "points": x[0] + y[0]}, {"roster_id": 2, "points": x[1] + y[1]}]
                     for x, y in zip(a, b)])
    c.get = lambda url, fname, max_age_h=0: next(versions)
    d = c.matchups_consensus("L", 6)
    assert {m["roster_id"]: m["points"] for m in d} == {1: 15, 2: 3}
    assert "each team's majority" in c.failures[-1] and "may be off" not in c.failures[-1]
    assert (tmp_path / "matchups/week_6_stable.json").exists()
    # one team with no majority -> falls back exactly as before
    versions = iter([[{"roster_id": 1, "points": p}, {"roster_id": 2, "points": 0}] for p in (1, 2, 3, 1, 4)])
    c.get = lambda url, fname, max_age_h=0: next(versions)
    assert c.matchups_consensus("L", 7) and "no majority" in c.failures[-1]


def test_old_pregame_look_is_not_proof_he_sat_at_tip():
    """Dec 16 2026: a 5 PM look had a player on the bench (he was listed Out). The user started him before his
    7 PM tip and he scored 38, which counted. The engine treated the 5 PM look as 'benched at tip', dropped the
    38 and told the user to sit him 'with no score to lose'. A look two hours before tip proves nothing."""
    snap = make_snap()
    g = next(x for x in snap.team_games["MEM"] if x.date == "2026-11-25")
    snap.lineup_obs = [(g.tip - timedelta(hours=2), set()), (g.tip + timedelta(hours=10), {"2090"})]
    assert played_as_starter(snap, "2090", g) is None                     # unknown: trust Sleeper's own score
    # the same bench look 10 minutes before tip still counts as evidence
    snap.lineup_obs = [(g.tip - timedelta(minutes=10), set()), (g.tip + timedelta(hours=10), {"2090"})]
    assert played_as_starter(snap, "2090", g) is False


def test_unchanged_lineup_records_last_seen_time():
    from types import SimpleNamespace
    snap = make_snap()
    state = {}
    el.observe(snap, CFG, state)
    snap.now = snap.now + timedelta(hours=1)
    el.observe(snap, CFG, state)
    o = state["lineup_obs"][str(snap.week)]
    assert len(o) == 1 and o[0]["seen"] == snap.now.isoformat()
    pts = el.expand(o)
    assert [p[0] for p in pts] == [snap.now - timedelta(hours=1), snap.now]


def test_lineup_span_covering_tip_is_proof():
    """Fable review: an unchanged lineup keeps only first and last look; a bench look at 9:00 still seen at 19:30
    covers a 19:00 tip, so he sat at tip (no false 'counted' / inferred lock)."""
    from optimize.lock import benched_at_tip
    snap = make_snap()
    g = next(x for x in snap.team_games["MEM"] if x.date == "2026-11-25")
    raw = [{"t": (g.tip - timedelta(hours=10)).isoformat(), "starters": ["1380"], "seen": (g.tip + timedelta(minutes=30)).isoformat()}]
    snap.lineup_obs, snap.lineup_spans = el.expand(raw), el.spans(raw)
    assert benched_at_tip(snap, "2090", g) is True
    assert played_as_starter(snap, "2090", g) is False
    raw = [{"t": (g.tip - timedelta(hours=10)).isoformat(), "starters": ["2090"], "seen": (g.tip + timedelta(minutes=30)).isoformat()}]
    snap.lineup_obs, snap.lineup_spans = el.expand(raw), el.spans(raw)
    assert played_as_starter(snap, "2090", g) is True and benched_at_tip(snap, "2090", g) is False


def test_feed_diff_names_fields_not_values():
    from data.sleeper import _diff_fields
    v = [[{"roster_id": 1, "points": 1, "starters": ["a"]}, {"roster_id": 2, "points": 5}],
         [{"roster_id": 1, "points": 2, "starters": ["a"]}, {"roster_id": 2, "points": 6}],
         [{"roster_id": 1, "points": 3, "starters": ["b"]}]]
    out = _diff_fields(v)
    assert out == "points, roster list, starters"          # names only, stable order (count, then name)


def test_matchup_consensus_takes_newest_when_only_scores_flap(tmp_path):
    """Dec 17 2026 review: week 9 copies differed only in points / players_points / starters_points on most
    teams (stats posting), so neither whole nor per-team majority existed and the engine used 'the most common'.
    PR #23 then took the copy with the highest total, assuming scores only rise. In a lock-in league they don't:
    an unlocked slot counts his LATEST game, which can be lower, so the older copy can have the higher total.
    For the week being played: the newest LIVE copy by request order (when no version comes back after being
    replaced), else our team's majority among live copies, else uncertain."""
    from data.sleeper import SleeperClient
    c = SleeperClient(tmp_path)
    c.my_roster_id = 1
    (tmp_path / "matchups").mkdir()

    def live_get(versions):
        def get(url, fname, max_age_h=0):
            c.fetched[fname] = "live"
            return next(versions)
        return get
    # each copy moves forward, the last one has a LOWER total than an earlier one: request order wins, not the total
    copies = [(10, 5), (12, 5), (12, 7), (14, 9), (11, 6)]
    versions = iter([[{"roster_id": 1, "points": a, "starters_points": [a]}, {"roster_id": 2, "points": b, "starters_points": [b]}]
                     for a, b in copies])
    c.get = live_get(versions)
    d = c.matchups_consensus("L", 9)                       # no stable copy for week 9 yet
    assert {m["roster_id"]: m["points"] for m in d} == {1: 11, 2: 6}
    assert "used the newest" in c.failures[-1] and "highest total" not in c.failures[-1]
    # copies flap back and forth (order unreliable): our team's majority among the live copies
    copies = [(10, 5), (14, 9), (10, 5), (14, 9), (10, 8)]
    versions = iter([[{"roster_id": 1, "points": a, "starters_points": [a]}, {"roster_id": 2, "points": b, "starters_points": [b]}]
                     for a, b in copies])
    c.get = live_get(versions)
    d = c.matchups_consensus("L", 11)
    assert {m["roster_id"]: m["points"] for m in d} == {1: 10, 2: 8}
    assert "our team's majority" in c.failures[-1]
    # cached copies (failed requests) carry no request order: no 'newest' pick from them
    versions = iter([[{"roster_id": 1, "points": a, "starters_points": [a]}] for a in (10, 12, 14, 11, 13)])
    c.get = lambda url, fname, max_age_h=0: next(versions)
    c.matchups_consensus("L", 12)
    assert "used the newest" not in c.failures[-1] and "uncertain" in c.failures[-1]
    # a roster/starters change is not a score-only difference: the old fallback still applies
    versions = iter([[{"roster_id": 1, "points": 1, "starters": [s]}] for s in ("a", "b", "c", "a", "d")])
    c.get = lambda url, fname, max_age_h=0: next(versions)
    c.matchups_consensus("L", 10)
    assert "used the newest" not in c.failures[-1]
