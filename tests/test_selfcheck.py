from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import yaml

from model.distributions import ModelBook
from optimize import selfcheck as sc
from optimize.montecarlo import Draws, solve_team
from tests.test_locks import make_snap

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
CFG["locks"]["ineligible"] = {}


def solved(jerome=50.0):
    snap = make_snap(jerome=jerome)
    book = ModelBook(snap.logs, snap.players, snap.proj, CFG)
    dr = Draws(book, 4000, 3)
    opp = solve_team(snap, 8, book, dr)
    me = solve_team(snap, 10, book, dr, vs=opp.totals)
    return snap, book, dr, opp, me


def test_overturns_planted_bad_call():
    snap, book, dr, opp, me = solved(jerome=60.0)          # a big counting score: lock is clearly right
    d = next(x for x in me.decisions if x.pid == "2090")
    assert d.choice == "lock"
    d.choice = "hold"                                         # plant a bad call
    res = sc.check_decisions(snap, book, me, opp.totals, dr)
    r = next(x for x in res if x["pid"] == "2090")
    assert r["overturned"] and r["from_call"] == "hold" and r["call"] == "lock"
    assert next(x for x in me.decisions if x.pid == "2090").choice == "lock"


def test_keeps_good_call():
    snap, book, dr, opp, me = solved(jerome=60.0)
    res = sc.check_decisions(snap, book, me, opp.totals, dr)
    r = next(x for x in res if x["pid"] == "2090")
    assert not r["overturned"] and r["call"] == "lock" and r["diff"] > 0


def test_paired_and_noise_rule():
    opp = np.zeros(1000)
    a = np.ones(1000)
    b = np.r_[np.ones(990), -np.ones(10)]
    diff, se = sc.paired(a, b, opp)
    assert abs(diff - 0.01) < 1e-12 and se > 0
    assert sc.beats(0.02, 0.001) and not sc.beats(0.004, 0.0001) and not sc.beats(0.02, 0.015)


def test_proof_line_format():
    CT = ZoneInfo("America/Chicago")
    class G:
        def __init__(self, d, h, m):
            self.date, self.tip = d, datetime(2026, 11, int(d[-2:]), h, m, tzinfo=CT)
    r = dict(games=[(G("2026-11-27", 18, 30), 0.97), (G("2026-11-29", 17, 0), 0.97)], bar=31.2, x=33.0, call="lock",
             runner="hold", pwin=0.596, runner_pwin=0.545, diff=0.051, se=0.001, tie=False, sleeper="agrees", overturned=False)
    assert sc.proof_line(r, "2026-11-27") == ("Games left: 6:30 (97%), Sun 5:00 (97%) · bar 31.2 vs 33.0 · "
                                               "lock 59.6% vs ride 54.5% (+5.1 ± 0.1) · Sleeper agrees")


def test_projection_crosscheck_flags_big_gaps():
    snap, book, dr, opp, me = solved()
    assert sc.proj_crosscheck(snap, book, ["1380"]) == []                 # no Sleeper projection -> nothing to compare
    snap.proj["1380"] = {"2026-11-27": 200.0}                             # absurd projection -> flagged
    book._news_cache = {}
    f = sc.proj_crosscheck(snap, book, ["1380"])
    assert f and f[0]["date"] == "2026-11-27" and f[0]["sleeper"] == 200.0


def test_lock_proof_prices_every_option_including_bench_and_replace():
    """Dec 16 2026: 'lock 69.5% vs ride 69.0%' hid the third option Michael asked about: bench him now and
    use the slot for bench players later in the week. The proof now lists all three, naming who fills."""
    from optimize import selfcheck as sc
    r = dict(call="lock", pwin=0.695, runner="hold", runner_pwin=0.69, diff=0.005, se=0.0005, tie=False, games=[],
             bar=32.6, x=32.5, all_pwin={"lock": 0.695, "hold": 0.69, "ride": 0.67}, bench_fill="Johnson Thu, Silva Sat")
    line = sc.proof_line(r, "2026-12-16")
    assert "all options: lock 69.5%; keep him in 69.0%; bench him and play Johnson Thu, Silva Sat 67.0%" in line


def test_bench_fill_names_himself_when_he_returns_later():
    """Dec 16 2026 test email said 'bench him (nobody to fill the slot) 69.4%' for a player the bench plan puts
    straight back in for his later games."""
    from types import SimpleNamespace as NS
    from optimize import selfcheck as sc
    g = NS(tip=None, date="2026-12-18")
    plan = NS(slots=[NS(seq=[NS(pid="p", game=g)])])
    snap = NS(pname=lambda p: "Some Player")
    assert sc._fill_names(snap, plan, 0, "p") == "him again 2026-12-18"


def test_ruled_out_game_reads_ruled_out_not_zero_percent():
    """Dec 17: 'Games left: 6:00 (0%), Sat 7:00 (60%)' for a player ruled out tonight."""
    from types import SimpleNamespace as NS
    from datetime import datetime
    g1 = NS(date="2026-12-17", tip=datetime(2026, 12, 17, 18, 0))
    g2 = NS(date="2026-12-19", tip=datetime(2026, 12, 19, 19, 0))
    r = dict(games=[(g1, 0.0), (g2, 0.6)], call="ride", pwin=0.9, bar=None, x=None)
    line = sc.proof_line(r, "2026-12-17")
    assert line.startswith("Games left: 6:00 (ruled out), Sat 7:00 (60%)")
    assert sc.playable([(g1, 0.0), (g2, 0.6)]) == [g2]
