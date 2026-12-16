"""Dec 16 2026 email: 'Move Pritchard into SG ... self-check: Klay Thompson is better beyond noise, start him instead'.
Klay was a free agent (needs a drop) and the engine never adopts a pickup here, so the line told the user to do
something the plan doesn't do. A free-agent runner-up is reported as such and never counts as an overturn."""
import numpy as np

from optimize import selfcheck as sc


def _c(source):
    rng = np.random.default_rng(0)
    opp = rng.normal(100, 10, 4000)
    pick_t = rng.normal(100, 10, 4000)
    best_t = pick_t + 15                                   # clearly better on every path
    return [dict(slot="SG", moved=True, pick=dict(name="Pick", pwin=0.5, tot=pick_t),
                 runners_up=[dict(name="Best", source=source, drop="Spare", pwin=0.6, tot=best_t)])], opp


def test_free_agent_runner_up_is_not_an_overturn():
    c, opp = _c("FA")
    r = sc.check_swaps(c, opp)[0]
    assert not r["overturned"] and r["fa_better"] and r["best_drop"] == "Spare"


def test_bench_runner_up_still_overturns():
    c, opp = _c("bench")
    r = sc.check_swaps(c, opp)[0]
    assert r["overturned"] and not r["fa_better"]
