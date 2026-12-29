"""Open roster spots (Dec 29 2026): every email recommends pickups for empty spots, says where the pickup starts,
and prices him against a baseline run the same way (no phantom gain). Anonymised synthetic data."""
import copy

from data.loader import GameLog
from tests import test_score_crosscheck as X


def _snap(fa_games=True):
    snap = X.make_snap(sleeper_pts=(0.0, 0.0))          # 4 players, 5 roster spots: one is empty
    snap.players["f1"] = dict(first_name="Fay", last_name="Free", team="TG", fantasy_positions=["SF"], position="SF")
    snap.team_games["TG"] = X.games("TG", [("2026-11-27", 19, False, False), ("2026-11-29", 18, False, False)]
                                    if fa_games else [])
    snap.logs["f1"] = [GameLog("f1", f"2026-11-{d:02d}", 5, "TG", "XXX", 45.0 + (d % 4) * 3) for d in range(10, 22)]
    snap.offline = True
    return snap


def _run(monkeypatch, tmp_path, snap, mode="postgame"):
    from data import news as nw
    import main as M
    monkeypatch.setattr(nw, "apply", lambda *a, **k: [])
    cfg = copy.deepcopy(X.CFG)
    cfg["cache_dir"] = str(tmp_path)
    ctx, _ = M.analyse(snap, cfg, mode, {}, {})
    return ctx


def test_post_game_email_recommends_a_pickup_for_the_open_spot(monkeypatch, tmp_path):
    from report import email as em
    ctx = _run(monkeypatch, tmp_path, _snap())
    w = next(w for w in ctx["waivers"] if w["add"] == "Fay Free")
    assert w["recommend"] and w["drop"] is None
    assert w["plan"].startswith("UTIL tonight 7:00 PM"), "says where the pickup starts"
    body = em.text(ctx)
    assert "+Fay Free / no drop (open roster spot)" in body and "then start him: UTIL tonight" in body
    assert body.count("add him (WAIVERS) and start him here") == 1, "one pickup is started in one slot only"


def test_pickup_with_no_games_left_adds_nothing(monkeypatch, tmp_path):
    ctx = _run(monkeypatch, tmp_path, _snap(fa_games=False))
    w = next((w for w in ctx["waivers"] or [] if w["add"] == "Fay Free"), None)
    assert w is None or (abs(w["dpwin"]) < 1e-9 and not w["recommend"]), "no phantom gain from a different baseline"


def test_pickup_who_plays_tonight_gets_an_exact_lineup_move(monkeypatch, tmp_path):
    ctx = _run(monkeypatch, tmp_path, _snap())
    card = next(c for c in ctx["move_cards"] if c["text"].startswith("Pick up Fay Free"))
    assert "(open roster spot, no drop) and start him at UTIL tonight" in card["text"] and " sits" in card["text"]


def test_second_pickup_shows_its_gain_on_top_of_the_first():
    from report import email as em
    w = dict(add="Two", dpwin=0.002, dplayoff=0.0005, drop=None, on_top_of=["One"])
    assert "on top of One" in em.watch_line(w)


def test_watch_line_says_when_the_open_spots_are_taken():
    from report import email as em
    w = dict(add="Two", dpwin=0.02, dplayoff=0.01, drop=None, spots_full=1)
    assert "only open spot goes to the pick above" in em.watch_line(w)
