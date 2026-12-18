"""One email must never tell the user to both keep and bench the same player (Dec 12 2026: 'bench' and 'ride'
for the same PG in one email). Anonymised replay of that email's structure."""
import copy

from optimize import consistency as cons


def _dec12_ctx():
    lineup = [
        dict(slot="PG", player="Dan Murr", was="Pat Prit", game="vs MIN", tip="8:00PM", lock="last game", note=""),
        dict(slot="SG", player="Sam Hend", was="Jay Walt", game="vs ATL", tip="9:00PM", lock="22.9", note=""),
        dict(slot="SF", player="Cam John", was="", game="@UTA", tip="8:30PM", lock="22.4", note=""),
        dict(slot="F", player="Tom Silv", was="Dee Quee", game="@PHI", tip="6:30PM", lock="29.0", note=""),
    ]
    players = [
        dict(group="OPEN", slot="PG", name="Pat Prit", pill="RIDE", pts=None, reason="Next game Sun 2:00 PM.",
             proof="Games left: Sun 2:00 (97%) · his last game counts if he stays in", back_in="SG for his Sun 2:00 PM game",
             why_not_pull="Why not pull him? ... keeping him beats it by +4.5 ± 0.1pp."),
        dict(group="OPEN", slot="SG", name="Jay Walt", pill="BENCH", pts=17.0,
             reason="Bench him: frees SG for a player who plays sooner. Forfeits his 17.0."),
        dict(group="OPEN", slot="SF", name="Cam John", pill="RIDE", pts=None, reason="Next game 8:30 PM."),
        dict(group="OPEN", slot="F", name="Dee Quee", pill="BENCH", pts=29.0,
             reason="Bench him: frees F for a player who plays sooner. Forfeits his 29.0."),
    ]
    move_cards = [
        dict(text="Move Dan Murr into PG, Jay Walt to bench (forfeits his 17.0)", dpwin=0.06),   # old order-pairing bug
        dict(text="Move Sam Hend into SG, Dee Quee to bench (forfeits his 29.0)", dpwin=0.002),
        dict(text="Move Tom Silv into F", dpwin=None),
        dict(text="Pull Jay Walt now: pick up Dun Robi (instant until his 4:00 PM tip) for Nor Powe and start him", dpwin=0.019,
             kind="pull_fa", out="Jay Walt", **{"in": "Dun Robi"}, drop="Nor Powe", tip="4:00 PM", game=""),
        dict(text="Pull Cam John now: pick up Dun Robi (instant until his 4:00 PM tip) for Nor Powe and start him", dpwin=0.046,
             kind="pull_fa", out="Cam John", **{"in": "Dun Robi"}, drop="Nor Powe", tip="4:00 PM", game=""),
    ]
    return dict(lineup=lineup, players=players, move_cards=move_cards, do_now=[], assumptions=[])


def test_dec12_email_is_flagged_as_contradictory():
    bad = cons.contradictions(_dec12_ctx())
    text = " ".join(bad)
    assert "Pat Prit" in text                       # benched in the lineup, RIDE + "keep him" in his row
    assert "Cam John" in text                       # kept in the lineup, "Pull Cam John now" card
    assert "displaces Pat Prit" in text             # PG card named the wrong player to bench


def _fixed_cards(ctx):
    # build_view now pairs by slot; mimic its output
    ctx["move_cards"][0]["text"] = "Move Dan Murr into PG, Pat Prit to bench (no score to lose)"
    ctx["move_cards"][1]["text"] = "Move Sam Hend into SG, Jay Walt to bench (forfeits his 17.0)"
    ctx["move_cards"][2]["text"] = "Move Tom Silv into F, Dee Quee to bench (forfeits his 29.0)"
    return ctx


def test_reconcile_leaves_one_consistent_plan_and_never_edits_the_lineup():
    ctx = _fixed_cards(_dec12_ctx())
    lineup_before = copy.deepcopy(ctx["lineup"])
    cons.reconcile(ctx)
    assert cons.contradictions(ctx) == []
    assert ctx["lineup"] == lineup_before                      # the priced plan is never edited
    prit = next(r for r in ctx["players"] if r["name"] == "Pat Prit")
    assert prit["pill"] == "SIT TONIGHT" and "Back in at SG" in prit["reason"] and "why_not_pull" not in prit
    # the +4.6pp pull for a kept starter survives as ONE optional alternative; the one for a benched player is gone
    opt = [c for c in ctx["move_cards"] if c.get("kind") == "optional"]
    assert len(opt) == 1 and opt[0]["out"] == "Cam John" and opt[0]["text"].startswith("Optional, instead of the lineup")
    assert not any(c.get("kind") in ("pull_fa", "pull_bench") for c in ctx["move_cards"])


def test_pull_under_the_bar_is_dropped_and_row_says_he_stays():
    ctx = _fixed_cards(_dec12_ctx())
    ctx["move_cards"][4]["dpwin"] = 0.019
    ctx["players"][2]["why_not_pull"] = "Why not pull him? ... picking up Dun Robi - that is better by +1.9 ± 0.1pp."
    cons.reconcile(ctx)
    assert not [c for c in ctx["move_cards"] if c.get("kind")]
    assert "so he stays" in ctx["players"][2]["why_not_pull"] and cons.contradictions(ctx) == []


def test_displaced_starter_with_a_score_is_told_he_forfeits_it():
    ctx = _fixed_cards(_dec12_ctx())
    ctx["players"][0]["pts"] = 17.0
    cons.reconcile(ctx)
    assert next(r for r in ctx["players"] if r["name"] == "Pat Prit")["reason"].endswith("Forfeits his 17.0.")


def test_bench_call_kept_as_placeholder_is_not_a_conflict():
    ctx = _dec12_ctx()
    ctx["move_cards"] = []
    ctx["players"] = [dict(group="OPEN", slot="SF", name="Cam John", pill="BENCH", pts=12.0, reason="Bench him: ...")]
    cons.reconcile(ctx)
    assert ctx["players"][0]["pill"] == "RIDE" and cons.contradictions(ctx) == []


def test_two_util_rows_do_not_cause_false_alarm():
    ctx = dict(lineup=[dict(slot="UTIL", player="A A", was="B B"), dict(slot="UTIL", player="C C", was="D D")],
               players=[], move_cards=[dict(text="Move C C into UTIL, D D to bench (no score to lose)")], do_now=[])
    assert cons.contradictions(ctx) == []


def test_recommended_pickup_dropping_a_starter_is_a_conflict():
    ctx = _dec12_ctx()
    ctx["move_cards"] = []
    ctx["players"] = []
    ctx["waivers"] = [dict(recommend=True, add="X Y", drop="Cam John")]
    assert any("drops him" in c for c in cons.contradictions(ctx))


def test_consistent_email_passes_untouched():
    ctx = _dec12_ctx()
    ctx["move_cards"] = []
    ctx["players"] = [p for p in ctx["players"] if p["name"] == "Cam John"]
    before = copy.deepcopy(ctx)
    assert cons.reconcile(ctx) == [] and ctx == before and cons.contradictions(ctx) == []


def test_placeholder_row_drops_why_not_pull_that_contradicts_it():
    """Dec 17: a ruled-out SG kept as a tonight placeholder read 'the plan gives up his 13.0 later this week'
    and, two lines down, 'Why not pull him? pulling him throws away his 13.0 ... keeping him beats it'."""
    ctx = dict(lineup=[dict(slot="SG", player="Kai Irvi", was="", game="", tip="", lock="", note="ruled out tonight; placeholder")],
               players=[dict(group="OPEN", slot="SG", name="Kai Irvi", pill="BENCH", pts=13.0, reason="Bench him.",
                             proof="Games left: 6:00 (ruled out), Sat 7:00 (60%)",
                             why_not_pull="Why not pull him? pulling Irvi throws away his 13.0; the best alternative is "
                                          "Jay Walt from your bench (Fri 6:00 PM, ~23) - keeping him beats it by +0.0 ± 0.0pp.")],
               move_cards=[], do_now=[], assumptions=[])
    cons.reconcile(ctx)
    row = ctx["players"][0]
    assert "placeholder" in row["reason"] and "gives up his 13.0" in row["reason"]
    assert "why_not_pull" not in row
